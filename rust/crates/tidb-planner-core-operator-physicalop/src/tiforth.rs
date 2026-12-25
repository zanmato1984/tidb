// Copyright 2026 PingCAP, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! How a physical plan node runs with TiForth (#refine:#189).
//!
//! The executor's segmenter cuts a final physical plan once, where
//! `physical_optimize` ends, and marks each node it decides
//! ([`TiForthMark`]). A segment is a chain of nodes TiForth runs as one host
//! executor: its root carries the bound segment, its other members name the
//! root. The mark travels with the plan: a cached plan, an Apply worker's
//! copy and an index join's inner copy share the bound segment. Before each
//! execution the executor compares the inputs the cut read with the
//! execution's and cuts the plan again where they differ. This crate cannot
//! reach the executor's binders, so the segment and those inputs are opaque
//! here.

use std::any::Any;
use std::borrow::Cow;
use std::fmt::Debug;
use std::sync::Arc;

/// The segmenter's decision for one node.
#[derive(Clone, Debug, Default)]
pub enum TiForthMark {
    /// Not decided by the segmenter: a node of a plan that never passed it
    /// (a fast point plan, a plan a test builds), or an operator whose
    /// TiForth route the executor still decides while it builds. It is
    /// built as the executor builds it without a mark.
    #[default]
    Unplanned,
    /// A node the host keeps (a reader, UnionScan, Lock, Apply, IndexJoin,
    /// CTE, ...): it has no TiForth form.
    Host {
        /// What the cut that decided it read: a cut that left every node
        /// TiForth could run undecided (`Unplanned`) is found by it.
        cut: Arc<dyn TiForthCut>,
    },
    /// A node TiForth could run that runs natively.
    Native {
        /// Its inventory reason, as the route receipt records it.
        reason: &'static str,
        /// The check that decided it, as the route receipt records it.
        cause: Cow<'static, str>,
        /// What the cut that decided it read.
        cut: Arc<dyn TiForthCut>,
    },
    /// A member of a segment: it has no executor of its own.
    Member {
        /// The plan id of the segment's root.
        root: i32,
    },
    /// The root of a segment: the segment, bound once for every execution
    /// of this plan.
    Root(Arc<dyn TiForthSegment>),
}

/// The inputs one cut read, as the executor compares them before each
/// execution.
pub trait TiForthCut: Any + Send + Sync + Debug {
    /// The executor's inputs, to compare.
    fn as_any(&self) -> &dyn Any;
}

/// A bound segment, opaque to the planner.
pub trait TiForthSegment: Any + Send + Sync + Debug {
    /// The inputs the cut that bound it read.
    fn cut(&self) -> &Arc<dyn TiForthCut>;
    /// The bytes it holds, for the plan cache's memory accounting.
    fn memory_usage(&self) -> usize;
    /// The executor's segment, to lower.
    fn as_any(&self) -> &dyn Any;
}

impl TiForthMark {
    /// The inputs the cut that marked this node read; `None` for a node no
    /// cut decided, or a member (its root's segment holds them).
    #[must_use]
    pub fn cut(&self) -> Option<&Arc<dyn TiForthCut>> {
        match self {
            Self::Host { cut } | Self::Native { cut, .. } => Some(cut),
            Self::Root(segment) => Some(segment.cut()),
            Self::Unplanned | Self::Member { .. } => None,
        }
    }

    /// The bytes the mark holds for its plan: a root's segment.
    #[must_use]
    pub fn memory_usage(&self) -> usize {
        match self {
            Self::Root(segment) => segment.memory_usage(),
            Self::Unplanned | Self::Host { .. } | Self::Native { .. } | Self::Member { .. } => 0,
        }
    }
}

/// What cuts a final physical plan into TiForth segments: the executor's
/// segmenter, for the statement whose plan it is.
pub trait TiForthSegmenter {
    /// Plans the TiForth calls of `plan` and marks each of its nodes
    /// ([`TiForthMark`]), including those of the parts it holds in fields
    /// (a CTE's seed and recursive parts, a Shuffle's data sources).
    ///
    /// # Errors
    ///
    /// An internal error of a binder: the statement fails with it.
    fn cut(&self, plan: &mut crate::PhysicalPlan) -> Result<(), tidb_planner_core_base::PlanError>;
}
