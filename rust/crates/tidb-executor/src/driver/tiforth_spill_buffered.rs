//! Encoded-page staging for a single temporary run. Only the I/O lane
//! accesses the file. The caller still gets one admitted Arrow page at a time.

use std::future::ready;
use std::io::{self, Read};
use std::mem::size_of;
use std::ops::Range;

use arrow_schema::ArrowError;
use tidb_chunk::chunk_util::SealedDiskReader;
use tidb_tiforth_statement::{try_spill_buffer, SpillBuffer};

use super::{
    map_disk_error, page, submit, submit_pages, Dispose, Origin, ReadPage, Reader, Relaxed,
    RunLayout, SiteId, SpillFuture, SpillPage, SpillRead, SpillWriter, Writer, READ_SCRATCH,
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

/// Where `write` puts the bytes of a page.
type Output<'a> = &'a mut dyn FnMut(&[u8]) -> io::Result<()>;

/// Put a page of `len` bytes behind the others in the buffer, which has room for it.
fn stage(
    writer: &mut Writer,
    len: usize,
    write: impl FnOnce(Output<'_>, &RunLayout) -> Result<(), ArrowError>,
) -> Result<(), ArrowError> {
    let buffer = writer
        .buffer
        .as_mut()
        .expect("buffered run has a writer buffer");
    let stop = buffer.len + HEADER + len;
    let output = &mut buffer.data.buffer[buffer.len..stop];
    let (header, mut output) = output.split_at_mut(HEADER);
    header.copy_from_slice(&(len as u64).to_le_bytes());
    write(
        &mut |bytes| io::Write::write_all(&mut output, bytes),
        &writer.layout,
    )?;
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

/// Whether a page of `len` bytes is the first of its run and needs an I/O job. Such
/// a run uses the ordinary format throughout: large pages avoid extra framing and
/// speculative windows on readback.
fn starts_large(writer: &mut Writer, len: usize) -> bool {
    let used = writer.buffer.as_ref().unwrap().len;
    let large = len > WINDOW - HEADER && used == 0 && !writer.file.0.is_open();
    if large {
        writer.buffer = None;
    }
    large
}

pub(super) fn append(
    mut owner: Box<Dispose<Writer>>,
    page: SpillPage,
) -> SpillFuture<Box<dyn SpillWriter>> {
    let writer = owner.get_mut();
    let len = match writer
        .check_page(&page)
        .and_then(|()| page::encoded_len(&writer.layout, &page))
    {
        Ok(len) => len,
        Err(error) => return Box::pin(ready(Err(error))),
    };
    if starts_large(writer, len) {
        return owner.append(page);
    }
    let used = writer.buffer.as_ref().unwrap().len;
    let fits = len <= WINDOW - HEADER;
    if fits && len + HEADER <= WINDOW - used {
        let result = stage(writer, len, |mut to, layout| {
            page::write(&mut to, layout, &page)
        });
        return Box::pin(ready(result.map(|()| owner as Box<dyn SpillWriter>)));
    }
    submit(move || {
        let writer = owner.get_mut();
        writer.live.0.check()?;
        flush(writer)?;
        if fits {
            stage(writer, len, |mut to, layout| {
                page::write(&mut to, layout, &page)
            })?;
        } else {
            writer.open_file()?;
            writer
                .charge
                .consume(HEADER, &writer.live.0.statement)
                .map_err(|error| map_disk_error(error.into()))?;
            writer.file.0.write(&(len as u64).to_le_bytes())?;
            writer.write_page(&page)?;
            writer.live.0.writes.fetch_add(1, Relaxed);
            writer.live.0.check()?;
        }
        Ok(owner as Box<dyn SpillWriter>)
    })
}

/// Stage the pages, each with the rows up to one of `ends`. Those that find no room
/// go to the I/O lane in one job.
pub(super) fn append_pages(
    mut owner: Box<Dispose<Writer>>,
    page: SpillPage,
    ends: Vec<usize>,
) -> SpillFuture<Box<dyn SpillWriter>> {
    let writer = owner.get_mut();
    let first = writer
        .check_page(&page)
        .and_then(|()| page::encoded_rows_len(&writer.layout, &page, 0..ends[0]));
    match first {
        Ok(len) if starts_large(writer, len) => return submit_pages(owner, page, ends),
        Ok(_) => {}
        Err(error) => return Box::pin(ready(Err(error))),
    }
    let staged = match stage_pages(writer, &page, &ends) {
        Ok(staged) if staged == ends.len() => {
            return Box::pin(ready(Ok(owner as Box<dyn SpillWriter>)));
        }
        Ok(staged) => staged,
        Err(error) => return Box::pin(ready(Err(error))),
    };
    submit(move || {
        let writer = owner.get_mut();
        writer.live.0.check()?;
        let mut start = staged.checked_sub(1).map_or(0, |last| ends[last]);
        for &end in &ends[staged..] {
            let rows = start..end;
            start = end;
            if stage_rows(writer, &page, rows.clone())? {
                continue;
            }
            flush(writer)?;
            if stage_rows(writer, &page, rows.clone())? {
                continue;
            }
            // It is larger than the buffer.
            let len = page::encoded_rows_len(&writer.layout, &page, rows.clone())?;
            writer.open_file()?;
            let Writer {
                charge,
                live,
                file,
                layout,
                ..
            } = &mut *writer;
            let mut write = |bytes: &[u8]| {
                charge.consume(bytes.len(), &live.0.statement)?;
                file.0.write(bytes).map(|_| ())
            };
            write(&(len as u64).to_le_bytes()).map_err(|error| map_disk_error(error.into()))?;
            page::write_rows(&mut write, layout, &page, rows).map_err(map_disk_error)?;
            live.0.writes.fetch_add(1, Relaxed);
            live.0.check()?;
        }
        Ok(owner as Box<dyn SpillWriter>)
    })
}

/// Stage these pages until one finds no room. Returns how many are staged.
fn stage_pages(writer: &mut Writer, page: &SpillPage, ends: &[usize]) -> Result<usize, ArrowError> {
    let mut start = 0;
    for (index, &end) in ends.iter().enumerate() {
        if !stage_rows(writer, page, start..end)? {
            return Ok(index);
        }
        start = end;
    }
    Ok(ends.len())
}

/// Stage these rows as a page if the buffer has room for it.
fn stage_rows(
    writer: &mut Writer,
    page: &SpillPage,
    rows: Range<usize>,
) -> Result<bool, ArrowError> {
    let len = page::encoded_rows_len(&writer.layout, page, rows.clone())?;
    let used = writer.buffer.as_ref().map_or(WINDOW, |buffer| buffer.len);
    if len.saturating_add(HEADER) > WINDOW - used {
        return Ok(false);
    }
    stage(writer, len, |mut to, layout| {
        page::write_rows(&mut to, layout, page, rows)
    })?;
    Ok(true)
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

fn from_window(reader: &mut Reader) -> Result<Option<SpillPage>, ArrowError> {
    let Some(window) = reader.window.as_ref() else {
        return Ok(None);
    };
    let Some(payload) = window.page_at(reader.offset)? else {
        return Ok(None);
    };
    let len = payload.len();
    let mut input = Slice(payload);
    let page = page::read(&mut input, &reader.run.get().layout, &reader.memory)?;
    if !input.0.is_empty() {
        return Err(ArrowError::ComputeError(
            "native spill page length mismatch".into(),
        ));
    }
    let end = reader.offset + HEADER + len;
    advance(reader, end)?;
    Ok(Some(page))
}

/// Move the next page to `pages` if the window has it.
pub(super) fn join_next(
    reader: &mut Reader,
    pages: &mut page::Pages,
) -> Result<page::Joined, ArrowError> {
    let Some(window) = reader.window.as_ref() else {
        return Ok(page::Joined::No);
    };
    let Some(payload) = window.page_at(reader.offset)? else {
        return Ok(page::Joined::No);
    };
    let len = payload.len();
    let joined = pages.push(len, |room| {
        room.copy_from_slice(payload);
        Ok(())
    })?;
    if joined == page::Joined::Yes {
        let end = reader.offset + HEADER + len;
        advance(reader, end)?;
    }
    Ok(joined)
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
        Ok(Some(page)) => return Box::pin(ready(Ok(SpillRead::Page { page, reader }))),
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
                let page = from_window(&mut reader)?.ok_or_else(|| {
                    ArrowError::ComputeError("native spill page changed within a sealed run".into())
                })?;
                return Ok(SpillRead::Page { page, reader });
            }
        }
        let end = reader.offset + HEADER + len;
        let mut input = ReadPage {
            file,
            len: end,
            offset: reader.offset + HEADER,
        };
        let page = page::read(&mut input, &run.layout, &reader.memory)?;
        if input.offset != end {
            return Err(ArrowError::ComputeError(
                "native spill page length mismatch".into(),
            ));
        }
        let handle = input.file.into_opened_handle();
        advance(&mut reader, end)?;
        reader.keep_fallback_handle(handle);
        Ok(SpillRead::Page { page, reader })
    })
}
