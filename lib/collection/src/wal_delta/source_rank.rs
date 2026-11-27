use std::cmp::Reverse;

use super::ahead_clocks::AheadClocks;
use super::{WalDeltaBounds, WalDeltaError, check_clocks};
use crate::shards::local_shard::clock_map::RecoveryPoint;
use crate::shards::shard::PeerId;

/// How likely a source is to resolve a WAL delta for a recovering peer
///
/// The rank comes from the source's clocks and WAL delta bounds, without reading its WAL. It
/// runs the clock checks of [`super::resolve_wal_delta`] exactly, and estimates whether the WAL
/// scan reaches far enough back.
///
/// A source that covers the recovery point always ranks above one that needs a repair, even if
/// its record estimate exceeds what its WAL delta scan can read. The repair overwrites the
/// recovering peer's orphan operations, while the covering source has them. Even if its WAL delta
/// fails, the fallback transfer copies its state, with those operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SourceRank {
    /// The source has every clock of the recovery point, at its tick or above
    Covers { records: RecordEstimate },
    /// The recovering peer is ahead of the source only on its own clocks
    ///
    /// The WAL delta transfer repairs the recovering peer's orphan operations.
    NeedsRepair { records: RecordEstimate },
    /// The source didn't report its WAL delta bounds, on an older version
    Unknown,
    /// The source can't resolve the WAL delta
    Fails(SourceRankFailure),
}

/// Records of the WAL delta compared with the records the WAL delta scan can read
///
/// Each update advances one clock by one tick, so the ticks the source is ahead approximate the
/// records of the delta. Ticks can have gaps, so the estimate can be too high.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecordEstimate {
    /// The WAL delta scan can likely read every record of the delta
    Fits {
        /// How many more records the WAL delta scan could read than the delta likely has
        spare_records: u64,
    },
    /// The delta likely has more records than the WAL delta scan can read
    Exceeds { records: u64, tagged_records: u64 },
}

/// Why a source can't resolve a WAL delta, see [`SourceRank::Fails`]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SourceRankFailure {
    /// The recovering peer is ahead on clocks of other peers
    AheadOnClocksOfOtherPeers(RecoveryPoint),
    /// A clock check fails
    Clocks(WalDeltaError),
}

impl SourceRank {
    /// Rank a source for the `recovery_point` of `recovering_peer`
    ///
    /// `newest_clocks` is the source's recovery point, and `bounds` are its WAL delta bounds.
    pub fn new(
        recovery_point: &RecoveryPoint,
        recovering_peer: PeerId,
        newest_clocks: &RecoveryPoint,
        bounds: Option<&WalDeltaBounds>,
    ) -> Self {
        let Some(bounds) = bounds else {
            return Self::Unknown;
        };

        let ahead_clocks = AheadClocks::new(recovery_point, newest_clocks, recovering_peer);

        let mut recovery_point = recovery_point.clone();

        let needs_repair = match ahead_clocks {
            AheadClocks::None => false,

            AheadClocks::OtherPeers(ahead_clocks) => {
                let failure = SourceRankFailure::AheadOnClocksOfOtherPeers(ahead_clocks);
                return Self::Fails(failure);
            }

            AheadClocks::Own(ahead_clocks) => {
                // The WAL delta transfer drops the clocks we don't know, and lowers the others to
                // the recovering peer's last record at or below our tick. Finding that record
                // needs a scan of the recovering peer's WAL, so assume it's at our exact tick.
                for clock_tag in ahead_clocks
                    .same_clocks_in(newest_clocks)
                    .iter_as_clock_tags()
                {
                    if clock_tag.clock_tick == 0 {
                        recovery_point.remove_clock(clock_tag);
                    } else {
                        recovery_point.set_clock(clock_tag);
                    }
                }

                true
            }
        };

        let clock_check = check_clocks(
            recovery_point.clone(),
            newest_clocks.clone(),
            bounds.cutoff.clone(),
        );

        if let Err(err) = clock_check {
            return Self::Fails(SourceRankFailure::Clocks(err));
        }

        let records = RecordEstimate::new(
            newest_clocks.ticks_ahead_of(&recovery_point),
            bounds.tagged_records,
        );

        if needs_repair {
            Self::NeedsRepair { records }
        } else {
            Self::Covers { records }
        }
    }

    /// Key to sort sources by, best first
    ///
    /// Sorts by rank, and within a rank, sources whose record estimate fits come first, by the
    /// most spare records, then sources whose estimate exceeds the least.
    pub fn sort_key(&self) -> (u8, Reverse<u64>, u64) {
        match self {
            Self::Covers { records } => records.sort_key(0),
            Self::NeedsRepair { records } => records.sort_key(2),
            Self::Unknown => (4, Reverse(0), 0),
            Self::Fails(_) => (5, Reverse(0), 0),
        }
    }
}

impl RecordEstimate {
    fn new(records: u64, tagged_records: u64) -> Self {
        match tagged_records.checked_sub(records) {
            Some(spare_records) => Self::Fits { spare_records },
            None => Self::Exceeds {
                records,
                tagged_records,
            },
        }
    }

    fn sort_key(&self, rank: u8) -> (u8, Reverse<u64>, u64) {
        match self {
            Self::Fits { spare_records } => (rank, Reverse(*spare_records), 0),

            Self::Exceeds {
                records,
                tagged_records,
            } => (rank + 1, Reverse(0), records - tagged_records),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RECOVERING_PEER: PeerId = 1;
    const OTHER_PEER: PeerId = 2;

    fn fits(spare_records: u64) -> RecordEstimate {
        RecordEstimate::Fits { spare_records }
    }

    fn bounds(tagged_records: u64) -> WalDeltaBounds {
        WalDeltaBounds {
            cutoff: RecoveryPoint::default(),
            tagged_records,
        }
    }

    #[test]
    fn test_unknown_without_bounds() {
        let mut recovery_point = RecoveryPoint::default();
        recovery_point.insert_with_token(OTHER_PEER, 0, 5, 5);

        let rank = SourceRank::new(&recovery_point, RECOVERING_PEER, &recovery_point, None);

        assert_eq!(rank, SourceRank::Unknown);
    }

    #[test]
    fn test_covers() {
        let mut recovery_point = RecoveryPoint::default();
        recovery_point.insert_with_token(OTHER_PEER, 0, 5, 5);

        // 3 records on a clock the recovering peer knows, 2 on a clock it doesn't
        let mut newest_clocks = RecoveryPoint::default();
        newest_clocks.insert_with_token(OTHER_PEER, 0, 8, 8);
        newest_clocks.insert_with_token(OTHER_PEER, 1, 2, 2);

        let rank = SourceRank::new(
            &recovery_point,
            RECOVERING_PEER,
            &newest_clocks,
            Some(&bounds(10)),
        );

        assert_eq!(rank, SourceRank::Covers { records: fits(5) });
    }

    #[test]
    fn test_covers_equal() {
        let mut recovery_point = RecoveryPoint::default();
        recovery_point.insert_with_token(OTHER_PEER, 0, 5, 5);

        let rank = SourceRank::new(
            &recovery_point,
            RECOVERING_PEER,
            &recovery_point,
            Some(&bounds(0)),
        );

        assert_eq!(rank, SourceRank::Covers { records: fits(0) });
    }

    /// The recovering peer is one tick ahead on its own clock, and has an own clock the source
    /// doesn't know. Neither counts as a record of the delta.
    #[test]
    fn test_needs_repair() {
        let mut recovery_point = RecoveryPoint::default();
        recovery_point.insert_with_token(RECOVERING_PEER, 0, 6, 60);
        recovery_point.insert_with_token(RECOVERING_PEER, 1, 1, 10);
        recovery_point.insert_with_token(OTHER_PEER, 0, 5, 5);

        let mut newest_clocks = RecoveryPoint::default();
        newest_clocks.insert_with_token(RECOVERING_PEER, 0, 5, 5);
        newest_clocks.insert_with_token(OTHER_PEER, 0, 7, 7);

        let rank = SourceRank::new(
            &recovery_point,
            RECOVERING_PEER,
            &newest_clocks,
            Some(&bounds(4)),
        );

        assert_eq!(rank, SourceRank::NeedsRepair { records: fits(2) });
    }

    #[test]
    fn test_fails_ahead_on_clocks_of_other_peers() {
        let mut recovery_point = RecoveryPoint::default();
        recovery_point.insert_with_token(OTHER_PEER, 0, 6, 6);

        let mut newest_clocks = RecoveryPoint::default();
        newest_clocks.insert_with_token(OTHER_PEER, 0, 5, 5);

        let rank = SourceRank::new(
            &recovery_point,
            RECOVERING_PEER,
            &newest_clocks,
            Some(&bounds(10)),
        );

        assert!(matches!(
            rank,
            SourceRank::Fails(SourceRankFailure::AheadOnClocksOfOtherPeers(_)),
        ));
    }

    #[test]
    fn test_fails_cutoff() {
        let mut recovery_point = RecoveryPoint::default();
        recovery_point.insert_with_token(OTHER_PEER, 0, 5, 5);

        let mut newest_clocks = RecoveryPoint::default();
        newest_clocks.insert_with_token(OTHER_PEER, 0, 8, 8);

        let mut cutoff = RecoveryPoint::default();
        cutoff.insert_with_token(OTHER_PEER, 0, 6, 6);

        let bounds = WalDeltaBounds {
            cutoff,
            tagged_records: 10,
        };

        let rank = SourceRank::new(
            &recovery_point,
            RECOVERING_PEER,
            &newest_clocks,
            Some(&bounds),
        );

        assert_eq!(
            rank,
            SourceRank::Fails(SourceRankFailure::Clocks(WalDeltaError::Cutoff)),
        );
    }

    /// The source didn't see the recovering peer's own clock at all. The repair drops it, and the
    /// recovery point is empty.
    #[test]
    fn test_fails_repair_leaves_empty_recovery_point() {
        let mut recovery_point = RecoveryPoint::default();
        recovery_point.insert_with_token(RECOVERING_PEER, 0, 1, 10);

        let mut newest_clocks = RecoveryPoint::default();
        newest_clocks.insert_with_token(OTHER_PEER, 0, 3, 3);

        let rank = SourceRank::new(
            &recovery_point,
            RECOVERING_PEER,
            &newest_clocks,
            Some(&bounds(10)),
        );

        assert_eq!(
            rank,
            SourceRank::Fails(SourceRankFailure::Clocks(WalDeltaError::Empty)),
        );
    }

    /// The source covers the recovery point, but the WAL delta scan can read fewer records than
    /// the delta likely has
    #[test]
    fn test_covers_estimate_exceeds() {
        let mut recovery_point = RecoveryPoint::default();
        recovery_point.insert_with_token(OTHER_PEER, 0, 5, 5);

        let mut newest_clocks = RecoveryPoint::default();
        newest_clocks.insert_with_token(OTHER_PEER, 0, 8, 8);

        let rank = SourceRank::new(
            &recovery_point,
            RECOVERING_PEER,
            &newest_clocks,
            Some(&bounds(2)),
        );

        let records = RecordEstimate::Exceeds {
            records: 3,
            tagged_records: 2,
        };

        assert_eq!(rank, SourceRank::Covers { records });
    }

    /// A covering source ranks above a source that needs a repair, even if its record estimate
    /// exceeds what its WAL delta scan can read
    #[test]
    fn test_sort_key() {
        let failure = SourceRankFailure::Clocks(WalDeltaError::Cutoff);

        let exceeds = |records| RecordEstimate::Exceeds {
            records,
            tagged_records: 2,
        };

        let mut ranks = vec![
            SourceRank::Fails(failure.clone()),
            SourceRank::Unknown,
            SourceRank::NeedsRepair {
                records: exceeds(3),
            },
            SourceRank::NeedsRepair { records: fits(9) },
            SourceRank::Covers {
                records: exceeds(5),
            },
            SourceRank::Covers {
                records: exceeds(3),
            },
            SourceRank::Covers { records: fits(1) },
            SourceRank::Covers { records: fits(5) },
        ];

        ranks.sort_by_key(SourceRank::sort_key);

        let expected = vec![
            SourceRank::Covers { records: fits(5) },
            SourceRank::Covers { records: fits(1) },
            SourceRank::Covers {
                records: exceeds(3),
            },
            SourceRank::Covers {
                records: exceeds(5),
            },
            SourceRank::NeedsRepair { records: fits(9) },
            SourceRank::NeedsRepair {
                records: exceeds(3),
            },
            SourceRank::Unknown,
            SourceRank::Fails(failure),
        ];

        assert_eq!(ranks, expected);
    }
}
