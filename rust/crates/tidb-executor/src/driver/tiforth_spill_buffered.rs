//! Encoded-page staging for a single temporary run. Only the I/O lane
//! accesses the file. The caller still gets one admitted Arrow page at a time.

use std::future::ready;
use std::io::{self, Read};
use std::mem::size_of;

use arrow_schema::ArrowError;
use tidb_chunk::chunk_util::SealedDiskReader;
use tidb_tiforth_statement::{try_spill_buffer, SpillBuffer};

use super::{
    map_disk_error, page, submit, Dispose, Origin, ReadPage, Reader, RecordBatch, Relaxed, SiteId,
    SpillFuture, SpillRead, SpillWriter, Writer, READ_SCRATCH,
};

const WINDOW: usize = 4 * 1024;
const HEADER: usize = size_of::<u64>();
const WRITE_BUFFER: SiteId = SiteId::host(0xb993);
const READ_BUFFER: SiteId = SiteId::host(0xb994);

pub(super) struct WriteBuffer {
    data: SpillBuffer,
    len: usize,
}

pub(super) fn open_writer(origin: &Origin) -> Result<Option<WriteBuffer>, ArrowError> {
    Ok(try_buffer(origin, WINDOW, WRITE_BUFFER)?.map(|data| WriteBuffer { data, len: 0 }))
}

fn try_buffer(
    origin: &Origin,
    size: usize,
    site: SiteId,
) -> Result<Option<SpillBuffer>, ArrowError> {
    try_spill_buffer(&origin.statement, size, site)
        .map_err(|error| ArrowError::ExternalError(Box::new(error)))
}

fn encoded_size(batch: &RecordBatch) -> Result<usize, ArrowError> {
    let mut len = 0usize;
    page::write(
        &mut |bytes| {
            len = len
                .checked_add(bytes.len())
                .ok_or_else(|| io::Error::other("native spill page size overflow"))?;
            Ok(())
        },
        batch,
    )?;
    Ok(len)
}

fn stage(writer: &mut Writer, page: &RecordBatch, len: usize) -> Result<(), ArrowError> {
    let buffer = writer
        .buffer
        .as_mut()
        .expect("buffered run has a writer buffer");
    let stop = buffer.len + HEADER + len;
    let output = &mut buffer.data.buffer[buffer.len..stop];
    let (header, mut output) = output.split_at_mut(HEADER);
    header.copy_from_slice(&(len as u64).to_le_bytes());
    page::write(&mut |bytes| io::Write::write_all(&mut output, bytes), page)?;
    if !output.is_empty() {
        return Err(ArrowError::ComputeError(
            "native spill page size changed".into(),
        ));
    }
    writer
        .charge
        .consume(HEADER + len, &writer.live.0.statement)
        .map_err(|error| map_disk_error(error.into()))?;
    buffer.len = stop;
    writer.live.0.writes.fetch_add(1, Relaxed);
    writer.live.0.check()
}

pub(super) fn flush(writer: &mut Writer) -> Result<(), ArrowError> {
    let Some(buffer) = writer.buffer.as_ref() else {
        return Ok(());
    };
    if buffer.len == 0 {
        return Ok(());
    }
    writer.open_file()?;
    let buffer = writer.buffer.as_mut().unwrap();
    writer.file.0.write(&buffer.data.buffer[..buffer.len])?;
    buffer.len = 0;
    Ok(())
}

pub(super) fn append(
    mut owner: Box<Dispose<Writer>>,
    batch: RecordBatch,
) -> SpillFuture<Box<dyn SpillWriter>> {
    let writer = owner.get_mut();
    let len = match writer
        .check_page(&batch)
        .and_then(|()| encoded_size(&batch))
    {
        Ok(len) => len,
        Err(error) => return Box::pin(ready(Err(error))),
    };
    let used = writer.buffer.as_ref().unwrap().len;
    let fits = len <= WINDOW - HEADER;
    if !fits && used == 0 && !writer.file.0.is_open() {
        // A run whose first page already needs one I/O job can use the
        // ordinary format throughout. Large pages avoid extra framing and
        // speculative windows on readback.
        writer.buffer = None;
        return owner.append(batch);
    }
    if fits && len + HEADER <= WINDOW - used {
        let result = stage(writer, &batch, len);
        return Box::pin(ready(result.map(|()| owner as Box<dyn SpillWriter>)));
    }
    submit(move || {
        let writer = owner.get_mut();
        writer.live.0.check()?;
        flush(writer)?;
        if fits {
            stage(writer, &batch, len)?;
        } else {
            writer.open_file()?;
            writer
                .charge
                .consume(HEADER, &writer.live.0.statement)
                .map_err(|error| map_disk_error(error.into()))?;
            writer.file.0.write(&(len as u64).to_le_bytes())?;
            writer.write_page(&batch)?;
            writer.live.0.writes.fetch_add(1, Relaxed);
            writer.live.0.check()?;
        }
        Ok(owner as Box<dyn SpillWriter>)
    })
}

pub(super) struct ReadWindow {
    start: usize,
    data: SpillBuffer,
}

impl ReadWindow {
    fn page_at(&self, offset: usize) -> Result<Option<&[u8]>, ArrowError> {
        let bytes = &self.data.buffer[offset - self.start..];
        let Some(header) = bytes.get(..HEADER) else {
            return Ok(None);
        };
        let len = framed_size(header)?;
        Ok(bytes[HEADER..].get(..len))
    }
}

struct Slice<'a>(&'a [u8]);

impl Read for Slice<'_> {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        self.0.read(output)
    }
}

impl page::PageInput for Slice<'_> {
    fn remaining(&self) -> usize {
        self.0.len()
    }
}

fn framed_size(header: &[u8]) -> Result<usize, ArrowError> {
    let len = u64::from_le_bytes(header.try_into().expect("fixed spill header width"));
    usize::try_from(len)
        .map_err(|_| ArrowError::ComputeError("native spill page size overflow".into()))
}

fn advance(reader: &mut Reader, end: usize) -> Result<(), ArrowError> {
    let run = reader.run.get();
    run.live.0.reads.fetch_add(1, Relaxed);
    run.live.0.check()?;
    reader.offset = end;
    if reader
        .window
        .as_ref()
        .is_some_and(|window| !window.page_at(end).is_ok_and(|page| page.is_some()))
    {
        reader.window = None;
    }
    Ok(())
}

fn from_window(reader: &mut Reader) -> Result<Option<RecordBatch>, ArrowError> {
    let Some(window) = reader.window.as_ref() else {
        return Ok(None);
    };
    let Some(payload) = window.page_at(reader.offset)? else {
        return Ok(None);
    };
    let len = payload.len();
    let mut input = Slice(payload);
    let batch = page::read(&mut input, reader.run.get().schema.clone(), &reader.memory)?;
    if !input.0.is_empty() {
        return Err(ArrowError::ComputeError(
            "native spill page length mismatch".into(),
        ));
    }
    let end = reader.offset + HEADER + len;
    advance(reader, end)?;
    Ok(Some(batch))
}

fn read_exact_at(file: &SealedDiskReader<'_>, to: &mut [u8], offset: usize) -> io::Result<()> {
    if file.read_full_at(to, offset as i64)? != to.len() {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "truncated native spill run",
        ));
    }
    Ok(())
}

pub(super) fn read_next(mut reader: Box<Reader>) -> SpillFuture<SpillRead> {
    if let Err(error) = reader.run.get().live.0.check() {
        return Box::pin(ready(Err(error)));
    }
    if reader.offset == reader.run.get().len {
        return Box::pin(ready(Ok(SpillRead::Eof)));
    }
    match from_window(&mut reader) {
        Ok(Some(batch)) => return Box::pin(ready(Ok(SpillRead::Page { batch, reader }))),
        Ok(None) => {}
        Err(error) => return Box::pin(ready(Err(error))),
    }
    submit(move || {
        reader.window = None;
        let run = reader.run.get();
        run.live.0.check()?;
        let file = run.file.as_ref().expect("nonempty run owns a sealed file");
        let _scratch = run
            .live
            .0
            .scratch(file.read_scratch_bytes(), READ_SCRATCH)?;
        let file = reader.open_disk_reader()?;
        let remaining = run.len - reader.offset;
        if remaining < HEADER {
            return Err(ArrowError::ComputeError(
                "truncated native spill header".into(),
            ));
        }

        let mut header = [0; HEADER];
        read_exact_at(&file, &mut header, reader.offset)?;
        let len = framed_size(&header)?;
        if len > remaining - HEADER {
            return Err(ArrowError::ComputeError(
                "truncated native spill page".into(),
            ));
        }
        let window = if len <= WINDOW - HEADER {
            try_buffer(&run.live.0, remaining.min(WINDOW), READ_BUFFER)?
        } else {
            None
        };
        if let Some(mut data) = window {
            // A later frame can fail validation during lookahead. Let the
            // direct read report errors only for the page requested now.
            if read_exact_at(&file, &mut data.buffer, reader.offset).is_ok() {
                drop(file);
                reader.window = Some(ReadWindow {
                    start: reader.offset,
                    data,
                });
                let batch = from_window(&mut reader)?.ok_or_else(|| {
                    ArrowError::ComputeError("native spill page changed within a sealed run".into())
                })?;
                return Ok(SpillRead::Page { batch, reader });
            }
        }
        let end = reader.offset + HEADER + len;
        let mut input = ReadPage {
            file,
            len: end,
            offset: reader.offset + HEADER,
        };
        let batch = page::read(&mut input, run.schema.clone(), &reader.memory)?;
        if input.offset != end {
            return Err(ArrowError::ComputeError(
                "native spill page length mismatch".into(),
            ));
        }
        let handle = input.file.into_opened_handle();
        advance(&mut reader, end)?;
        reader.keep_fallback_handle(handle);
        Ok(SpillRead::Page { batch, reader })
    })
}
