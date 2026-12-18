use std::{
    cell::RefCell,
    sync::{OnceLock, atomic::Ordering},
};

pub use crate::thread::PvLine;
use crate::{
    board::Board,
    history::HistoryTables,
    movepick::{MainMovePicker, MainStage, QuiescenceMovePicker, creates_threat_on_board},
    param,
    parameters::*,
    stack::Stack,
    thread::{AspirationKind, AspirationWindow, RootMove, RootMoves, Status, ThreadData},
    time::{DynamicTimeState, Limits, TimeManager},
    transposition::{Bound, Entry as TtEntry, TranspositionTable, TtDepth},
    types::{MAX_PLY as MAX_PLY_USIZE, Move, Piece, PieceType, Score, Square, is_decisive, is_win},
};

pub const MATE_SCORE: i32 = Score::MATE;
const MAX_PLY: u16 = MAX_PLY_USIZE as u16;
const RECAPTURE_ONLY_DEPTH: i16 = -4;
pub const MATE_THRESHOLD: i32 = Score::MATE_IN_MAX;
const INFINITY: i32 = Score::INFINITE;

// Compile-time search configuration flags.
const CFG_DRAW_JITTER: u32 = 1 << 0;
const CFG_SELECTIVE: u32 = 1 << 1;
const CFG_LMR: u32 = 1 << 2;
const CFG_NMP: u32 = 1 << 3;
const CFG_RFP: u32 = 1 << 4;
const CFG_PROBCUT: u32 = 1 << 5;
const CFG_SEE: u32 = 1 << 6;
const CFG_LMP: u32 = 1 << 7;
const CFG_FP: u32 = 1 << 8;
const CFG_HP: u32 = 1 << 9;
const CFG_IIR: u32 = 1 << 10;
const CFG_SE: u32 = 1 << 11;
const CFG_RAZOR: u32 = 1 << 12;
const CFG_CHECKED_TT_CUT: u32 = 1 << 13;
const CFG_LQC: u32 = 1 << 14;
const CFG_QS_HP: u32 = 1 << 15;
const CFG_QS_FP: u32 = 1 << 16;
const CFG_QS_LMP: u32 = 1 << 17;
const CFG_QS_EARLY_CUT: u32 = 1 << 18;
const CFG_QS_SEE: u32 = 1 << 19;
const CFG_ROOT_IIR: u32 = 1 << 20;
const CFG_QS_STANDPAT: u32 = 1 << 21;
const CFG_QS_BOUND_AVG: u32 = 1 << 22;
const CFG_HINDSIGHT: u32 = 1 << 23;
const CFG_CORRHIST: u32 = 1 << 24;
const CFG_SE_HINDSIGHT: u32 = 1 << 25;
const CFG_ALPHA_REDUCE: u32 = 1 << 26;
const CFG_CLEAR_CUTOFF_BONUS: u32 = 1 << 27;
const CFG_TT_STORE_DISCOUNT: u32 = 1 << 28;
const CFG_MULTI_THREAT_CLOSURE: u32 = 1 << 29;
const CFG_LDSE: u32 = 1 << 30;
const CFG_ALL_SELECTIVE: u32 = CFG_SELECTIVE
    | CFG_LMR
    | CFG_NMP
    | CFG_RFP
    | CFG_PROBCUT
    | CFG_SEE
    | CFG_LMP
    | CFG_FP
    | CFG_HP
    | CFG_IIR
    | CFG_SE
    | CFG_RAZOR
    | CFG_CHECKED_TT_CUT
    | CFG_LQC
    | CFG_QS_HP
    | CFG_QS_FP
    | CFG_QS_LMP
    | CFG_QS_EARLY_CUT
    | CFG_QS_SEE
    | CFG_ROOT_IIR
    | CFG_QS_STANDPAT
    | CFG_QS_BOUND_AVG
    | CFG_HINDSIGHT
    | CFG_CORRHIST
    | CFG_SE_HINDSIGHT
    | CFG_ALPHA_REDUCE
    | CFG_CLEAR_CUTOFF_BONUS
    | CFG_TT_STORE_DISCOUNT
    | CFG_MULTI_THREAT_CLOSURE
    | CFG_LDSE;
const CFG_STANDARD: u32 = CFG_DRAW_JITTER | CFG_ALL_SELECTIVE;

thread_local! {
    static LOCAL_TT: RefCell<TranspositionTable> = RefCell::new(TranspositionTable::new(4));
    static LOCAL_HISTORY: RefCell<HistoryTables> = RefCell::new(HistoryTables::default());
}

/// Base LMR reduction term in 1_000 = 1 ply fixed-point units: round(LMR_TABLE_SCALE * ln(depth) * ln(move_count)).
pub fn lmr_table_term(depth: u8, move_count: usize) -> i32 {
    static TABLE: OnceLock<[[i32; 128]; 128]> = OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let mut t = [[0; 128]; 128];
        for (d, row) in t.iter_mut().enumerate().skip(1) {
            for (m, cell) in row.iter_mut().enumerate().skip(1) {
                *cell = ((LMR_TABLE_SCALE as f64) * (d as f64).ln() * (m as f64).ln()).round() as i32;
            }
        }
        t
    });
    table[(depth as usize).clamp(1, 127)][move_count.clamp(1, 127)]
}

#[allow(clippy::too_many_arguments)]
fn compute_node_bias(
    pv_node: bool, in_check: bool, cut_node: bool, tt_pv: bool, improving: bool, tt_capture: bool,
    parent_reduction: i32, ply: u16, last_critical_ply: u16, laterality: i32,
) -> i32 {
    let pv_b: i32 = param!(LMR_PV_BIAS);
    let cut_b: i32 = param!(LMR_CUT_BIAS);
    let ttpv_b: i32 = param!(LMR_TT_PV_BONUS);
    let chk_b: i32 = param!(LMR_IN_CHECK_BONUS);
    let nimp_p: i32 = param!(LMR_NON_IMPROVING_PENALTY);
    let ttcap_p: i32 = param!(LMR_TT_CAPTURE_PENALTY);
    let pred_w: i32 = param!(LMR_PARENT_RED_WEIGHT);
    let crit_b: i32 = param!(LMR_CRIT_CHAIN_BONUS);
    let lat_p: i32 = param!(LMR_LATERALITY_PENALTY);

    let mut bias = if pv_node { pv_b } else { cut_b * cut_node as i32 - ttpv_b * tt_pv as i32 };
    bias -= chk_b * in_check as i32;
    bias += nimp_p * (!improving) as i32;
    bias += ttcap_p * tt_capture as i32;
    bias += pred_w * parent_reduction / LMR_SCALE;
    if !pv_node {
        let chain = ply.saturating_sub(last_critical_ply).min(8) as i32;
        bias -= crit_b * chain;
        bias += lat_p * laterality;
    }
    bias
}

const fn lmp_limit(depth: u8, improving: bool) -> usize {
    let d = depth as usize;
    3 + d * d + (improving as usize) * (1 + d * d / 2)
}

const fn plan_scout_retry(best_score: i32, score: i32, child_depth: u8, reduced_depth: u8) -> u8 {
    let mut retry_depth = child_depth;
    let margin_deeper =
        SCOUT_RETRY_BASE_MARGIN + SCOUT_RETRY_DEPTH_SCALE * (child_depth.saturating_sub(reduced_depth) as i32);
    if score > best_score.saturating_add(margin_deeper) {
        retry_depth = retry_depth.saturating_add(1);
    } else if score <= best_score.saturating_add(child_depth as i32) && retry_depth > 1 {
        retry_depth -= 1;
    }
    retry_depth
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct SearchResult {
    /// No move is selected at depth zero or when no legal move exists.
    /// A drawn root returns its first legal move at positive depth.
    pub best_move: Option<Move>,
    /// Root-side score: centipawns, or +/- (32_000 - plies to checkmate).
    /// Normal search jitters draws in -2..=2; zero-draw mode scores them zero.
    /// A checkmated root scores -32_000.
    pub score: i32,
    /// Visited nodes (moves made during search).
    pub nodes: u64,
    pv: PvLine,
}

impl SearchResult {
    /// Principal variation from the last completed root search.
    pub fn pv(&self) -> &[Move] {
        self.pv.as_slice()
    }
}

/// Fixed-depth alpha-beta search over legal moves with a quiescence tail.
/// Positive depth means plies to search before dropping into quiescence.
/// Depth zero evaluates the root directly when not in check and drops into
/// quiescence when in check; material draws and mates still apply at all
/// depths and quiescence leaves.
pub fn search(position: &Board, depth: u8) -> SearchResult {
    LOCAL_TT.with_borrow_mut(|tt| {
        LOCAL_HISTORY.with_borrow_mut(|history| {
            tt.clear(1);
            history.clear();
            run_search::<CFG_STANDARD>(position, depth, Some(tt), Some(history))
        })
    })
}

/// Fixed-depth search using an caller-provided transposition table.
pub fn search_with_tt(position: &Board, depth: u8, tt: &TranspositionTable) -> SearchResult {
    LOCAL_HISTORY.with_borrow_mut(|history| {
        history.clear();
        run_search::<CFG_STANDARD>(position, depth, Some(tt), Some(history))
    })
}

/// Fixed-depth search using caller-provided transposition and history tables.
pub fn search_with_context(
    position: &Board, depth: u8, tt: &TranspositionTable, history: &mut HistoryTables,
) -> SearchResult {
    run_search::<CFG_STANDARD>(position, depth, Some(tt), Some(history))
}

/// Search a position under explicit time, node, mate, or depth limits.
pub fn search_with_limits(
    position: &Board, limits: Limits, tt: &TranspositionTable, history: &mut HistoryTables,
) -> SearchResult {
    let tm = TimeManager::new(limits, position.fullmove_number(), DEFAULT_MOVE_OVERHEAD_MS);
    search_with_time_manager(position, tm, tt, history)
}

/// Search a position using a fully configured TimeManager (supporting combined limits and searchmoves).
pub fn search_with_time_manager(
    position: &Board, time_manager: TimeManager, tt: &TranspositionTable, history: &mut HistoryTables,
) -> SearchResult {
    let mut td = ThreadData::with_time_manager(position, time_manager, Some(tt), Some(history));
    let mut pv = PvLine::new();
    let max_depth = td.time_manager.max_depth();
    let (score, best_move) = run_iterative_search::<CFG_STANDARD>(&mut td, max_depth, &mut pv);
    debug_assert!(td.board == *position, "search did not undo every move");
    SearchResult { best_move, score, nodes: td.nodes, pv }
}

/// Entry point used by Lazy SMP worker threads in ThreadPool.
pub fn start_worker_search(td: &mut ThreadData<'_>, pv: &mut PvLine) -> (i32, Option<Move>) {
    let max_depth = td.time_manager.max_depth();
    run_iterative_search::<CFG_STANDARD>(td, max_depth, pv)
}

macro_rules! define_diagnostic_searches {
    ($($(#[$attr:meta])* $name:ident: $cfg:expr;)*) => {
        $(
            $(#[$attr])*
            pub fn $name(position: &Board, depth: u8) -> SearchResult {
                LOCAL_TT.with_borrow_mut(|tt| {
                    LOCAL_HISTORY.with_borrow_mut(|history| {
                        tt.clear(1);
                        history.clear();
                        run_search::<{ $cfg }>(position, depth, Some(tt), Some(history))
                    })
                })
            }
        )*
    };
}

define_diagnostic_searches! {
    /// The same selective search with recognized draws scored zero instead of jittered.
    search_with_zero_draws: CFG_ALL_SELECTIVE;
    /// The selective search with LMR disabled and recognized draws scored zero.
    search_without_lmr: CFG_ALL_SELECTIVE & !CFG_LMR;
    /// The selective search with NMP disabled and recognized draws scored zero.
    search_without_nmp: CFG_ALL_SELECTIVE & !CFG_NMP;
    /// The selective search with RFP disabled and recognized draws scored zero.
    search_without_rfp: CFG_ALL_SELECTIVE & !CFG_RFP;
    /// The selective search with ProbCut disabled and recognized draws scored zero.
    search_without_probcut: CFG_ALL_SELECTIVE & !CFG_PROBCUT;
    /// The selective search with main-loop SEE pruning disabled and recognized draws scored zero.
    search_without_see_pruning: CFG_ALL_SELECTIVE & !CFG_SEE;
    /// The selective search with Late Move Pruning (LMP) disabled and recognized draws scored zero.
    search_without_lmp: CFG_ALL_SELECTIVE & !CFG_LMP;
    /// The selective search with main-loop Futility Pruning (FP) disabled and recognized draws scored zero.
    search_without_fp: CFG_ALL_SELECTIVE & !CFG_FP;
    /// The selective search with Quiet-History Pruning (HP) disabled and recognized draws scored zero.
    search_without_hp: CFG_ALL_SELECTIVE & !CFG_HP;
    /// The selective search with cut-node Internal Iterative Reduction (IIR) disabled and recognized draws scored zero.
    search_without_iir: CFG_ALL_SELECTIVE & !CFG_IIR;
    /// The selective search with Singular Extensions (SE) disabled and recognized draws scored zero.
    search_without_se: CFG_ALL_SELECTIVE & !CFG_SE;
    /// The selective search with Razoring disabled and recognized draws scored zero.
    search_without_razoring: CFG_ALL_SELECTIVE & !CFG_RAZOR;
    /// The selective search with checked TT-capture cutoff disabled and recognized draws scored zero.
    search_without_checked_tt_cutoff: CFG_ALL_SELECTIVE & !CFG_CHECKED_TT_CUT;
    /// The selective search with post-move late-quiet closure disabled and recognized draws scored zero.
    search_without_late_quiet_closure: CFG_ALL_SELECTIVE & !CFG_LQC;
    /// The selective search with quiescence quiet-history pruning disabled and recognized draws scored zero.
    search_without_qs_history_pruning: CFG_ALL_SELECTIVE & !CFG_QS_HP;
    /// The selective search with quiescence capture-futility pruning disabled and recognized draws scored zero.
    search_without_qs_futility_pruning: CFG_ALL_SELECTIVE & !CFG_QS_FP;
    /// The selective search with quiescence late-capture pruning disabled and recognized draws scored zero.
    search_without_qs_late_capture_pruning: CFG_ALL_SELECTIVE & !CFG_QS_LMP;
    /// The selective search with quiescence history-backed early fail-high disabled and recognized draws scored zero.
    search_without_qs_early_cutoff: CFG_ALL_SELECTIVE & !CFG_QS_EARLY_CUT;
    /// The selective search with quiescence SEE pruning disabled and recognized draws scored zero.
    search_without_qs_see_pruning: CFG_ALL_SELECTIVE & !CFG_QS_SEE;
    /// The selective search with root and PV Internal Iterative Reduction (IIR) disabled and recognized draws scored zero.
    search_without_root_iir: CFG_ALL_SELECTIVE & !CFG_ROOT_IIR;
    /// The selective search with quiescence stand-pat fail-high handling disabled and recognized draws scored zero.
    search_without_qs_standpat_handling: CFG_ALL_SELECTIVE & !CFG_QS_STANDPAT;
    /// The selective search with quiescence post-loop bound-score averaging disabled and recognized draws scored zero.
    search_without_qs_bound_averaging: CFG_ALL_SELECTIVE & !CFG_QS_BOUND_AVG;
    /// The selective search with hindsight depth adjustment disabled and recognized draws scored zero.
    search_without_hindsight: CFG_ALL_SELECTIVE & !CFG_HINDSIGHT;
    /// The selective search with correction history disabled and recognized draws scored zero.
    search_without_correction_history: CFG_ALL_SELECTIVE & !CFG_CORRHIST;
    /// The selective search with singular-extension hindsight depth boost disabled and recognized draws scored zero.
    search_without_se_hindsight: CFG_ALL_SELECTIVE & !CFG_SE_HINDSIGHT;
    /// The selective search with post-alpha-raise effective depth reduction disabled and recognized draws scored zero.
    search_without_alpha_reduce: CFG_ALL_SELECTIVE & !CFG_ALPHA_REDUCE;
    /// The selective search with clear-cutoff history depth bonus disabled and recognized draws scored zero.
    search_without_clear_cutoff_bonus: CFG_ALL_SELECTIVE & !CFG_CLEAR_CUTOFF_BONUS;
    /// The selective search with cut-node TT store-depth discount disabled and recognized draws scored zero.
    search_without_tt_store_discount: CFG_ALL_SELECTIVE & !CFG_TT_STORE_DISCOUNT;
    /// The selective search with depth-1 multi-threat quiet closure disabled and recognized draws scored zero.
    search_without_multi_threat_closure: CFG_ALL_SELECTIVE & !CFG_MULTI_THREAT_CLOSURE;
    /// The selective search with low-depth singular extensions (LDSE) disabled and recognized draws scored zero.
    search_without_ldse: CFG_ALL_SELECTIVE & !CFG_LDSE;
}

/// Diagnostic search with zero draw scores and no selective QS pruning or TT/history/LMR/NMP/RFP/ProbCut/SEE/LMP/FP/HP/IIR/SE/Razoring/CheckedTtCut.
/// Keeps every evasion and capture eligible for independent minimax comparisons.
pub fn search_reference(position: &Board, depth: u8) -> SearchResult {
    run_search::<0>(position, depth, None, None)
}

fn run_search<const CFG: u32>(
    position: &Board, depth: u8, tt: Option<&TranspositionTable>, history: Option<&mut HistoryTables>,
) -> SearchResult {
    let mut td = ThreadData::new(position, tt, history);
    td.root_depth = depth;
    let mut pv = PvLine::new();

    let selective = (CFG & CFG_SELECTIVE) != 0;
    let (score, best_move) = if !selective || depth == 0 {
        let (score, best_move) = search_node::<CFG, true>(&mut td, -INFINITY, INFINITY, depth, false, 0, 0);
        if let Some(mv) = best_move {
            let line = td.pv_table.line(0);
            if line.is_empty() {
                pv.update(mv, &[]);
            } else {
                pv.update(line[0], &line[1..]);
            }
        }
        (score, best_move)
    } else {
        run_iterative_search::<CFG>(&mut td, depth, &mut pv)
    };

    debug_assert!(td.board == *position, "search did not undo every move");
    SearchResult { best_move, score, nodes: td.nodes, pv }
}

fn run_iterative_search<const CFG: u32>(
    td: &mut ThreadData<'_>, max_depth: u8, pv: &mut PvLine,
) -> (i32, Option<Move>) {
    let draw_jitter = (CFG & CFG_DRAW_JITTER) != 0;
    td.root_moves = RootMoves::with_filter(&td.board, td.time_manager.search_moves());
    if td.root_moves.is_empty() {
        let score = if td.board.in_check() { -MATE_SCORE } else { draw_score(draw_jitter, td.nodes) };
        if td.id == 0
            && !matches!(td.time_manager.limits(), Limits::Infinite)
            && let Some(shared) = td.shared
        {
            shared.status.set(Status::STOPPED);
        }
        if matches!(td.time_manager.limits(), Limits::Infinite)
            && let Some(shared) = td.shared
        {
            while shared.status.get() != Status::STOPPED {
                std::hint::spin_loop();
            }
        }
        return (score, None);
    }
    if td.board.is_draw(0) {
        let mv = td.root_moves.at(0).mv;
        pv.update(mv, &[]);
        if td.id == 0
            && !matches!(td.time_manager.limits(), Limits::Infinite)
            && let Some(shared) = td.shared
        {
            shared.status.set(Status::STOPPED);
        }
        if matches!(td.time_manager.limits(), Limits::Infinite)
            && let Some(shared) = td.shared
        {
            while shared.status.get() != Status::STOPPED {
                std::hint::spin_loop();
            }
        }
        return (draw_score(draw_jitter, td.nodes), Some(mv));
    }

    let multi_pv = td.multi_pv.min(td.root_moves.records.len()).max(1);
    let mut eval_stability: i32 = 0;
    let mut pv_stability: i32 = 0;
    let mut last_best_rootmove: Option<RootMove> = None;
    let mut soft_stop_voted = false;

    for step in 1..=max_depth {
        td.root_depth = step;
        td.root_moves.begin_depth_iteration(step);
        let prev_best_score = td.root_moves.aspiration_previous_score(0);

        for pv_idx in 0..multi_pv {
            let prev_score = td.root_moves.aspiration_previous_score(pv_idx);
            let mut window = AspirationWindow::new(step, prev_score, eval_stability, pv_stability);
            let mut aspiration_depth = step;
            let mut root_pv_move = td.root_moves.at(pv_idx).mv;

            loop {
                td.stack = Stack::default();
                let root_effective_depth = aspiration_depth.max(1);
                let score =
                    search_root::<CFG>(td, window.alpha, window.beta, root_effective_depth, pv_idx, root_pv_move);
                td.root_moves.sort_from(pv_idx);
                if td.stopped {
                    break;
                }

                match window.on_result(score) {
                    AspirationKind::FailHigh => {
                        if !is_decisive(score) && aspiration_depth > 3 {
                            aspiration_depth -= 1;
                        }
                        let winning_move = td.root_moves.at(pv_idx).mv;
                        if winning_move.is_present() {
                            root_pv_move = winning_move;
                        }
                    }
                    AspirationKind::FailLow => {
                        aspiration_depth = step;
                    }
                    AspirationKind::Exact => {
                        if let Some(shared) = td.shared {
                            let avg = td.root_moves.at(pv_idx).average;
                            shared.best_stats[pv_idx].fetch_max(
                                (u32::from(step) << 16) | ((avg + 32_768).clamp(0, 65_535) as u32),
                                Ordering::AcqRel,
                            );
                        }
                        break;
                    }
                }
            }

            if multi_pv > 1 {
                td.root_moves.sort_multi_pv_prefix(pv_idx);
            }
            if td.stopped {
                break;
            }
        }

        if let Some(shared) = td.shared
            && shared.status.get() == Status::STOPPED
        {
            td.stopped = true;
        }

        let top = *td.root_moves.at(0);
        if (top.current.score - top.average).abs() < EVAL_STABILITY_THRESHOLD {
            eval_stability += 1;
        } else {
            eval_stability = 0;
        }

        if last_best_rootmove.is_some_and(|last| last.mv == top.mv) {
            pv_stability += 1;
        } else {
            pv_stability = 0;
        }

        // Never replace a proven win from the prior completed iteration with a
        // weaker or incomplete result.
        let keeps_proven_win = last_best_rootmove.is_some_and(|last| last.current.keeps_proven_win_over(&top.current));

        let is_aborted_incomplete = td.stopped && (!top.searched_this_iteration || top.current.upperbound);

        if keeps_proven_win || is_aborted_incomplete {
            if let Some(last) = last_best_rootmove
                && let Some(pos) = td.root_moves.records.iter().position(|rm| rm.mv == last.mv)
            {
                td.root_moves.records.remove(pos);
                td.root_moves.records.insert(0, last);
                td.root_moves.records[0].current.upperbound = false;
                td.root_moves.records[0].current.lowerbound = false;
            }
        } else {
            last_best_rootmove = Some(top);
        }

        if td.stopped {
            break;
        }
        td.completed_depth = step;

        let winner = *td.root_moves.at(0);
        if td.id == 0
            && let Some(mate_moves) = td.time_manager.mate_moves()
            && is_decisive(winner.current.score)
            && MATE_SCORE - winner.current.score.abs() <= i32::from(mate_moves) * 2
        {
            if let Some(shared) = td.shared {
                shared.status.set(Status::STOPPED);
            }
            break;
        }

        let tm_state = DynamicTimeState {
            cur_score: winner.current.score,
            prev_score: prev_best_score.last,
            best_move_nodes: winner.nodes,
            total_nodes: td.nodes,
            pv_stability,
            eval_stability,
            best_move_changes: td.root_moves.best_move_changes,
            legal_root_moves: td.root_moves.records.len(),
        };

        if let Some(shared) = td.shared
            && td.thread_count > 1
        {
            if td.time_manager.should_stop_soft_now(&tm_state) {
                if !soft_stop_voted {
                    soft_stop_voted = true;
                    let votes = shared.soft_stop_votes.fetch_add(1, Ordering::AcqRel) + 1;
                    let majority = (td.thread_count * 65).div_ceil(100);
                    if votes >= majority {
                        shared.status.set(Status::STOPPED);
                        break;
                    }
                }
            } else if soft_stop_voted {
                soft_stop_voted = false;
                shared.soft_stop_votes.fetch_sub(1, Ordering::AcqRel);
            }
            if shared.status.get() == Status::STOPPED {
                break;
            }
        } else if td.time_manager.should_stop_soft_now(&tm_state) {
            if let Some(shared) = td.shared {
                shared.status.set(Status::STOPPED);
            }
            break;
        }
    }

    if td.id == 0
        && !matches!(td.time_manager.limits(), Limits::Infinite)
        && let Some(shared) = td.shared
    {
        shared.status.set(Status::STOPPED);
    }

    if matches!(td.time_manager.limits(), Limits::Infinite)
        && let Some(shared) = td.shared
    {
        while shared.status.get() != Status::STOPPED {
            std::hint::spin_loop();
        }
    }

    let winner = td.root_moves.at(0);
    let result = winner.active_result();
    *pv = result.pv;
    (result.score, Some(winner.mv))
}

#[inline]
fn reserves_tt_verification_ply(depth: u8, has_move: bool, entry: Option<TtEntry>) -> bool {
    depth >= IIR_MIN_DEPTH && (!has_move || entry.is_none_or(|e| e.depth + IIR_TT_DEPTH_GAP < depth as i32))
}

fn search_root<const CFG: u32>(
    td: &mut ThreadData<'_>, mut alpha: i32, beta: i32, mut root_effective_depth: u8, pv_idx: usize, work_item: Move,
) -> i32 {
    debug_assert!(-INFINITY <= alpha && alpha < beta && beta <= INFINITY);
    let selective = (CFG & CFG_SELECTIVE) != 0;
    let use_root_iir = (CFG & CFG_ROOT_IIR) != 0;
    let use_corrhist = (CFG & CFG_CORRHIST) != 0;
    let use_alpha_reduce = (CFG & CFG_ALPHA_REDUCE) != 0;
    let use_clear_cutoff_bonus = (CFG & CFG_CLEAR_CUTOFF_BONUS) != 0;
    let hash = td.board.hash();
    let entry = td.tt_entry(0);
    let tt_move = entry.map(|e| e.mv).filter(|&mv| mv.is_present() && td.board.is_legal(mv)).unwrap_or(Move::NULL);
    let work_item = if work_item.is_present() && td.board.is_legal(work_item) { work_item } else { Move::NULL };
    let priority_move = if work_item.is_present() { work_item } else { tt_move };

    let in_check = td.board.in_check();
    let mut psqt_eval = TtDepth::NONE_SCORE;
    let raw_eval = if in_check {
        TtDepth::NONE_SCORE
    } else if let Some(entry) = &entry
        && entry.raw_eval != TtDepth::NONE_SCORE
    {
        entry.raw_eval
    } else {
        let (ev, psqt) = td.evaluate();
        psqt_eval = psqt;
        if entry.is_none()
            && let Some(t) = td.tt
        {
            t.write(hash, TtDepth::EVAL_ONLY, ev, TtDepth::NONE_SCORE, Bound::None, Move::NULL, 0, true, false);
        }
        ev
    };

    let static_eval =
        if in_check { TtDepth::NONE_SCORE } else { correct_eval(td, selective && use_corrhist, raw_eval, 0) };
    td.stack[0].static_eval = static_eval;
    td.stack[0].psqt_eval = psqt_eval;
    td.stack[0].reduction = 0;
    td.stack[0].laterality = 0;
    td.stack[0].tt_pv = true;
    td.stack[2].cutoff_count = 0;
    if let Some(h) = td.history.as_deref_mut() {
        h.clear_child_killers(0);
    }

    if selective && use_root_iir && reserves_tt_verification_ply(root_effective_depth, work_item.is_present(), entry) {
        root_effective_depth -= 1;
    }

    let node_bias = compute_node_bias(true, in_check, false, true, false, priority_move.is_capture(), 0, 0, 0, 0);

    let mut picker = MainMovePicker::new(priority_move, true, [Move::NULL; 2], Move::NULL);
    let mut best_score = -INFINITY;
    let mut best_move = Move::NULL;
    let mut bound = Bound::Upper;
    let mut move_count = 0usize;

    let mut quiet_moves = [Move::NULL; 32];
    let mut quiet_len = 0usize;
    let mut noisy_moves = [Move::NULL; 32];
    let mut noisy_len = 0usize;

    while let Some(mv) = picker.next(&td.board, td.history.as_deref(), false, 0) {
        if !td.root_moves.is_eligible_at_root(pv_idx, mv) {
            continue;
        }
        move_count += 1;
        let child_depth = root_effective_depth - 1;
        let nodes_before = td.nodes;
        td.sel_depth = 1;
        td.pv_table.clear(1);

        let moved_piece = td.board.moved_piece(mv);
        let is_quiet = mv.is_quiet();
        let creates_threat = is_quiet && picker.creates_threat(&td.board, mv);
        let hist = td.history.as_deref().map_or(0, |h| {
            if is_quiet {
                h.quiet_history.get(td.board.all_threats(), creates_threat, td.board.side_to_move(), mv)
                    + h.conthist(0, 1, moved_piece, mv.to())
                    + h.conthist(0, 2, moved_piece, mv.to())
            } else {
                h.noisy_history.get(td.board.all_threats(), moved_piece, mv.to(), td.board.type_on(mv.capture_sq()))
            }
        });

        if let Some(h) = td.history.as_deref_mut() {
            h.continuation_history.remember(0, in_check, mv, moved_piece);
        }
        td.stack[0].mv = mv;
        td.stack[0].move_count = move_count as u16;
        td.stack[0].stat_score = hist;
        td.stack[0].creates_threat = creates_threat;
        td.stack[0].laterality = if move_count > 1 { (move_count.ilog2() as i32 - 1).max(0) } else { 0 };
        td.make_move(mv);
        let gives_check = td.board.in_check();

        let use_lmr = (CFG & CFG_LMR) != 0;
        let score = if move_count == 1 {
            td.stack[0].reduction = 0;
            -search_node::<CFG, true>(td, -beta, -alpha, child_depth, false, 1, 0).0
        } else {
            // At PV/Root nodes, LMR applies only to quiet moves.
            let mut reduced_depth = child_depth;
            let mut quotient = 0;
            if use_lmr && is_quiet && root_effective_depth >= 2 && child_depth >= 1 {
                let pv_relief = if td.nnue.is_some() { 1_000 } else { 0 };
                let tbl_scale: i32 = param!(LMR_TABLE_SCALE);
                let mut raw_reduction = lmr_table_term(root_effective_depth, move_count) * tbl_scale / LMR_TABLE_SCALE
                    + node_bias
                    - pv_relief
                    - hist / LMR_HIST_DIV
                    - LMR_CHECK_BONUS * gives_check as i32
                    - LMR_THREAT_BONUS * creates_threat as i32
                    + LMR_EXACT_BOUND_PENALTY * (bound == Bound::Exact) as i32
                    + LMR_CHILD_CUTOFF_PENALTY * (td.stack[1].cutoff_count > 2) as i32;
                if raw_reduction < 0 {
                    raw_reduction = 0;
                }
                quotient = raw_reduction / LMR_SCALE;
                let reduction_plies = quotient.min(child_depth as i32 - 1).max(0) as u8;
                reduced_depth = child_depth - reduction_plies;
            }

            td.stack[0].reduction = (child_depth as i32 - reduced_depth as i32) * LMR_SCALE;
            let mut scout = -search_node::<CFG, false>(td, -alpha - 1, -alpha, reduced_depth, true, 1, 1).0;
            td.stack[0].reduction = 0;

            let mut retry_depth = child_depth;
            if !td.stopped && quotient > 0 && scout > alpha && reduced_depth < child_depth {
                let margin_deeper = 60 + 10 * (child_depth.saturating_sub(reduced_depth) as i32);
                if scout > best_score.saturating_add(margin_deeper) {
                    retry_depth = child_depth.saturating_add(1);
                }
                if retry_depth > reduced_depth {
                    td.stack[0].reduction = (child_depth as i32 - retry_depth as i32) * LMR_SCALE;
                    scout = -search_node::<CFG, false>(td, -alpha - 1, -alpha, retry_depth, true, 1, 1).0;
                    td.stack[0].reduction = 0;
                }
            }

            if !td.stopped && scout > alpha && beta > alpha + 1 {
                td.stack[0].reduction = (child_depth as i32 - retry_depth as i32) * LMR_SCALE;
                let res = -search_node::<CFG, true>(td, -beta, -alpha, retry_depth, false, 1, 0).0;
                td.stack[0].reduction = 0;
                res
            } else {
                scout
            }
        };

        td.undo_move(mv);
        if td.stopped {
            return best_score;
        }

        let move_nodes = td.nodes - nodes_before;
        let sel_depth = td.sel_depth;
        let mut child_pv = PvLine::new();
        let line = td.pv_table.line(1);
        if !line.is_empty() {
            child_pv.update(line[0], &line[1..]);
        }
        td.root_moves.record_searched_move(
            pv_idx,
            mv,
            score,
            alpha,
            beta,
            move_count == 1,
            move_nodes,
            sel_depth,
            child_pv.as_slice(),
        );

        if score > best_score {
            if selective
                && use_alpha_reduce
                && move_count > 1
                && root_effective_depth >= ALPHA_REDUCE_MIN_DEPTH
                && score > alpha
                && score < beta
                && score > -MATE_THRESHOLD
            {
                root_effective_depth -= 1;
            }
            best_score = score;
            if score > alpha {
                best_move = mv;
                bound = Bound::Exact;
                if score >= beta {
                    bound = Bound::Lower;
                    break;
                }
                alpha = score;
                if pv_idx == 0
                    && mv != priority_move
                    && let Some(t) = td.tt
                {
                    t.write(hash, root_effective_depth as i32, raw_eval, score, Bound::Lower, mv, 0, true, false);
                }
            }
        }

        if mv.is_quiet() && quiet_len < 32 {
            quiet_moves[quiet_len] = mv;
            quiet_len += 1;
        } else if mv.is_noisy() && noisy_len < 32 {
            noisy_moves[noisy_len] = mv;
            noisy_len += 1;
        }
    }

    if best_score >= beta && best_move.is_present() {
        let hist_depth =
            root_effective_depth as i32 + i32::from(use_clear_cutoff_bonus && best_score >= beta + CLEAR_CUTOFF_MARGIN);
        update_histories_on_best_move(
            td,
            0,
            hist_depth,
            false,
            best_move,
            best_score,
            beta,
            &quiet_moves[..quiet_len],
            &noisy_moves[..noisy_len],
        );
    }

    if pv_idx == 0
        && let Some(t) = td.tt
    {
        let store_mv = if bound == Bound::Upper { Move::NULL } else { best_move };
        let store_depth = (root_effective_depth as i32 - i32::from(bound == Bound::Lower)).max(1);
        t.write(hash, store_depth, raw_eval, best_score, bound, store_mv, 0, true, true);
    }

    if selective && use_corrhist {
        maybe_update_correction_history(
            td,
            0,
            root_effective_depth as i32,
            in_check,
            best_move.is_present().then_some(best_move),
            bound,
            best_score,
            static_eval,
        );
    }

    best_score
}

fn search_node<const CFG: u32, const PV: bool>(
    td: &mut ThreadData<'_>, mut alpha: i32, beta: i32, mut depth: u8, cut_node: bool, ply: u16, last_critical_ply: u16,
) -> (i32, Option<Move>) {
    let draw_jitter = (CFG & CFG_DRAW_JITTER) != 0;
    let selective = (CFG & CFG_SELECTIVE) != 0;
    let use_lmr = (CFG & CFG_LMR) != 0;
    let use_nmp = (CFG & CFG_NMP) != 0;
    let use_rfp = (CFG & CFG_RFP) != 0;
    let use_probcut = (CFG & CFG_PROBCUT) != 0;
    let use_see = (CFG & CFG_SEE) != 0;
    let use_lmp = (CFG & CFG_LMP) != 0;
    let use_fp = (CFG & CFG_FP) != 0;
    let use_hp = (CFG & CFG_HP) != 0;
    let use_iir = (CFG & CFG_IIR) != 0;
    let use_root_iir = (CFG & CFG_ROOT_IIR) != 0;
    let use_se = (CFG & CFG_SE) != 0;
    let use_razoring = (CFG & CFG_RAZOR) != 0;
    let use_checked_tt_cut = (CFG & CFG_CHECKED_TT_CUT) != 0;
    let use_lqc = (CFG & CFG_LQC) != 0;
    let use_hindsight = (CFG & CFG_HINDSIGHT) != 0;
    let use_corrhist = (CFG & CFG_CORRHIST) != 0;
    let use_se_hindsight = (CFG & CFG_SE_HINDSIGHT) != 0;
    let use_alpha_reduce = (CFG & CFG_ALPHA_REDUCE) != 0;
    let use_clear_cutoff_bonus = (CFG & CFG_CLEAR_CUTOFF_BONUS) != 0;
    let use_tt_store_discount = (CFG & CFG_TT_STORE_DISCOUNT) != 0;
    let use_multi_threat_closure = (CFG & CFG_MULTI_THREAT_CLOSURE) != 0;
    let use_ldse = (CFG & CFG_LDSE) != 0;

    let ply_idx = ply as usize;
    let prior_move = if ply_idx > 0 { td.stack[ply_idx - 1].mv } else { Move::NULL };
    let previous = prior_move.is_present().then(|| prior_move.to());
    let parent_eval = if ply_idx > 0 { td.stack[ply_idx - 1].static_eval } else { TtDepth::NONE_SCORE };
    let parent_move_count = if ply_idx > 0 { td.stack[ply_idx - 1].move_count as usize } else { 0 };

    debug_assert!(-INFINITY <= alpha && alpha < beta && beta <= INFINITY);
    if PV {
        td.pv_table.clear(ply_idx);
        td.sel_depth = td.sel_depth.max(ply);
    }
    if td.check_limits() {
        return (0, None);
    }

    if depth == 0 {
        if ply == 0 && !td.board.has_legal_moves() {
            let score = if td.board.in_check() { -MATE_SCORE } else { draw_score(draw_jitter, td.nodes) };
            return (score, None);
        }
        return (quiescence::<CFG, PV>(td, alpha, beta, 0, ply, previous).0, None);
    }

    let draw = draw_score(draw_jitter, td.nodes);
    if ply > 0 && alpha < draw && td.board.upcoming_repetition(ply_idx) {
        alpha = draw;
        if alpha >= beta {
            return (alpha, None);
        }
    }

    let in_check = td.board.in_check();
    if ply > 0 {
        if td.board.is_draw(ply as isize) {
            if in_check && !td.board.has_legal_moves() {
                return (-MATE_SCORE + i32::from(ply), None);
            }
            return (draw, None);
        }
        if ply >= MAX_PLY {
            if in_check && !td.board.has_legal_moves() {
                return (-MATE_SCORE + i32::from(ply), None);
            }
            return (if in_check { draw } else { td.evaluate().0 }, None);
        }

        // Mate Distance Pruning (MDP)
        alpha = alpha.max(-MATE_SCORE + i32::from(ply));
        let mate_beta = beta.min(MATE_SCORE - i32::from(ply) - 1);
        if alpha >= mate_beta {
            return (alpha, None);
        }
    }

    let excluded_move = td.stack[ply_idx].excluded_move;
    let in_singular = excluded_move.is_present();

    let hash = td.board.hash();
    let entry = if selective && !in_singular {
        td.tt_entry(ply)
    } else {
        None
    };
    let mut tt_move = Move::NULL;
    // A singular verification re-enters this ply without a TT probe, so it
    // inherits the flag the outer node already stored for this ply.
    let mut tt_pv = if in_singular { td.stack[ply_idx].tt_pv } else { PV };

    if let Some(entry) = &entry {
        if entry.mv.is_present() && td.board.is_legal(entry.mv) {
            tt_move = entry.mv;
        }
        tt_pv |= entry.tt_pv;

        if !PV
            && ply > 0
            && entry.depth >= depth as i32
            && entry.score != TtDepth::NONE_SCORE
            && match entry.bound {
                Bound::Exact => true,
                Bound::Lower => entry.score >= beta && (cut_node || depth > 5),
                Bound::Upper => entry.score <= alpha && (!cut_node || depth > 5),
                Bound::None => false,
            }
        {
            if tt_move.is_quiet()
                && entry.score >= beta
                && parent_move_count < 4
                && let Some(h) = td.history.as_deref_mut()
            {
                let d = depth as i32;
                let quiet_bonus = (180 * d - 70).min(1_600);
                let cont_bonus = (100 * d - 70).min(1_100);
                let creates_threat = creates_threat_on_board(&td.board, tt_move);
                h.quiet_history.update(
                    td.board.all_threats(),
                    creates_threat,
                    td.board.side_to_move(),
                    tt_move,
                    quiet_bonus,
                );
                h.update_continuation_histories(ply_idx, td.board.moved_piece(tt_move), tt_move.to(), cont_bonus);
            }

            if td.board.fiftymove_clock() < 90 {
                return (entry.score, Some(tt_move));
            }
        }
    }

    let mut psqt_eval = TtDepth::NONE_SCORE;
    let raw_eval = if in_check {
        TtDepth::NONE_SCORE
    } else if in_singular {
        psqt_eval = td.stack[ply_idx].psqt_eval;
        td.stack[ply_idx].static_eval
    } else if let Some(entry) = &entry
        && entry.raw_eval != TtDepth::NONE_SCORE
    {
        entry.raw_eval
    } else {
        let (ev, psqt) = td.evaluate();
        psqt_eval = psqt;
        if selective
            && entry.is_none()
            && let Some(t) = td.tt
        {
            t.write(
                hash,
                TtDepth::EVAL_ONLY,
                ev,
                TtDepth::NONE_SCORE,
                Bound::None,
                Move::NULL,
                ply as isize,
                tt_pv,
                false,
            );
        }
        ev
    };

    let static_eval = if in_check {
        TtDepth::NONE_SCORE
    } else if in_singular {
        // Verification searches this same ply and reuses its corrected value.
        raw_eval
    } else {
        correct_eval(td, selective && use_corrhist, raw_eval, ply_idx)
    };
    td.stack[ply_idx].static_eval = static_eval;
    td.stack[ply_idx].psqt_eval = psqt_eval;
    td.stack[ply_idx].reduction = 0;
    td.stack[ply_idx].tt_pv = tt_pv;
    if ply_idx + 2 < td.stack.len() {
        td.stack[ply_idx + 2].cutoff_count = 0;
    }

    let parent_creates_threat = if ply_idx > 0 { td.stack[ply_idx - 1].creates_threat } else { false };

    // Parent-move quiet history update from static-eval surprise.
    if selective
        && !in_singular
        && ply > 0
        && !in_check
        && prior_move.is_quiet()
        && parent_eval != TtDepth::NONE_SCORE
        && (depth < 6 || entry.is_none())
        && let Some(h) = td.history.as_deref_mut()
    {
        let eval_delta = -(static_eval + parent_eval);
        if eval_delta != 0 {
            let bonus = (eval_delta * 6).clamp(-150, 300);
            h.quiet_history.update(
                td.board.prior_threats(),
                parent_creates_threat,
                !td.board.side_to_move(),
                prior_move,
                bonus,
            );
        }
    }

    if let Some(h) = td.history.as_deref_mut() {
        h.clear_child_killers(ply_idx);
    }
    let improving = td.stack.is_improving(ply_idx, in_check, static_eval);
    let parent_stat_score = if ply_idx > 0 { td.stack[ply_idx - 1].stat_score } else { 0 };
    let parent_reduction = if ply_idx > 0 { td.stack[ply_idx - 1].reduction } else { 0 };
    let parent_cut_node = if ply_idx > 0 { td.stack[ply_idx - 1].cut_node } else { false };
    let parent_laterality = if ply_idx > 0 { td.stack[ply_idx - 1].laterality } else { 0 };

    // Hindsight depth adjustment from parent LMR reduction
    if selective
        && use_hindsight
        && !in_singular
        && ply > 0
        && !in_check
        && parent_eval != TtDepth::NONE_SCORE
        && parent_reduction > 0
    {
        let eval_delta = static_eval + parent_eval;
        let h_ext_min: i32 = param!(HINDSIGHT_EXT_MIN_REDUCTION);
        let h_red_margin: i32 = param!(HINDSIGHT_REDUCTION_MARGIN);
        if parent_reduction >= h_ext_min
            && prior_move.is_quiet()
            && eval_delta < 0
            && static_eval < alpha
            && (depth as usize) < MAX_PLY_USIZE - 1
        {
            depth += 1;
        } else if !tt_pv && depth >= 2 && eval_delta > h_red_margin {
            depth -= 1;
        }
    }

    // Razoring
    let razor_base: i32 = param!(RAZOR_BASE);
    let razor_margin: i32 = param!(RAZOR_MARGIN);
    let razor_mv_margin: i32 = param!(RAZOR_MOVE_MARGIN);
    if selective
        && use_razoring
        && !in_singular
        && !PV
        && !in_check
        && depth <= RAZOR_MAX_DEPTH
        && !is_win(alpha)
        && static_eval + razor_base + (depth as i32) * razor_margin <= alpha
        && !entry.is_some_and(|e| e.bound == Bound::Lower && e.score > alpha)
    {
        let (q_score, q_move) = quiescence::<CFG, false>(td, alpha, beta, 0, ply, previous);
        if td.stopped {
            return (0, None);
        }
        if q_score <= alpha {
            return (q_score, None);
        }
        if tt_move.is_null() && q_score >= beta + razor_mv_margin {
            tt_move = q_move;
        }
    }

    // Reverse Futility Pruning (RFP)
    if selective
        && use_rfp
        && !in_singular
        && !tt_pv
        && !in_check
        && depth <= RFP_MAX_DEPTH
        && static_eval >= beta
        && !is_decisive(beta)
        && !is_decisive(static_eval)
    {
        let stm = td.board.side_to_move();
        let tt_below_beta = entry.is_some_and(|e| e.score != TtDepth::NONE_SCORE && e.score < beta);
        if !tt_below_beta && td.board.non_pawn_count(stm) > 0 {
            let no_threats_on_us = (td.board.all_threats() & td.board.colors(stm)).is_empty();
            let rfp_d: i32 = param!(RFP_DEPTH_MARGIN);
            let rfp_imp: i32 = param!(RFP_IMPROVING_BONUS);
            let rfp_nt: i32 = param!(RFP_NO_THREATS_BONUS);
            let rfp_div: i32 = param!(RFP_STAT_DIVISOR).max(1);
            let rfp_min: i32 = param!(RFP_MIN_MARGIN);
            let margin = (rfp_d * depth as i32
                - rfp_imp * i32::from(improving)
                - rfp_nt * i32::from(no_threats_on_us)
                + parent_stat_score / rfp_div)
                .max(rfp_min);
            if static_eval - margin >= beta {
                return ((static_eval + beta) / 2, None);
            }
        }
    }

    // Null Move Pruning (NMP)
    if selective
        && use_nmp
        && !in_singular
        && !PV
        && !in_check
        && prior_move.is_present()
        && depth >= NMP_MIN_DEPTH
        && ply >= td.stack.nmp_min_ply
        && !is_decisive(beta)
        && !is_decisive(static_eval)
    {
        let stm = td.board.side_to_move();
        let non_pawn_count = td.board.non_pawn_count(stm);
        let tt_upper_fail_low =
            entry.is_some_and(|e| e.bound == Bound::Upper && e.score != TtDepth::NONE_SCORE && e.score < beta);
        let nmp_shallow_m: i32 = param!(NMP_SHALLOW_MARGIN);
        let raw_deep_fl: i32 = param!(NMP_DEEP_FLOOR);
        // Theorem 23: Under continuous ATN-1 NNUE, NMP must never fire when `static_eval < beta`.
        let nmp_deep_fl: i32 = if td.nnue.is_some() { raw_deep_fl.max(0) } else { raw_deep_fl };
        let nmp_see_m: i32 = param!(NMP_TT_SEE_MARGIN);
        let eval_margin_ok = if depth <= NMP_SHALLOW_DEPTH {
            static_eval >= beta + nmp_shallow_m
        } else {
            static_eval >= beta + nmp_deep_fl
        };
        let tt_tactical_win = tt_move.is_noisy() && td.board.see_ge(tt_move, nmp_see_m);

        if !tt_upper_fail_low
            && eval_margin_ok
            && non_pawn_count > u32::from(depth > NMP_TWO_PIECE_DEPTH)
            && !tt_tactical_win
        {
            let diff = static_eval - beta;
            let nmp_div: i32 = param!(NMP_EXTRA_DIV).max(10);
            let extra = if diff < nmp_deep_fl { 0 } else { (diff.max(0) / nmp_div).min(NMP_EXTRA_CAP) };
            let reduction = NMP_BASE_REDUCTION + i32::from(improving) + depth as i32 / 4 + extra;
            let null_depth = (depth as i32 - reduction).max(0) as u8;

            if let Some(h) = td.history.as_deref_mut() {
                h.continuation_history.remember(ply_idx, false, Move::NULL, Piece::None);
            }
            td.stack[ply_idx].mv = Move::NULL;
            td.stack[ply_idx].move_count = 0;
            td.stack[ply_idx].stat_score = 0;
            td.stack[ply_idx].reduction = 0;
            td.stack[ply_idx].creates_threat = false;
            td.stack[ply_idx].laterality = parent_laterality;

            td.make_null_move();
            let null_score =
                -search_node::<CFG, false>(td, -beta, -beta + 1, null_depth, !cut_node, ply + 1, ply + 1).0;
            td.undo_null_move();
            if td.stopped {
                return (0, None);
            }

            if null_score >= beta {
                let pruned_score = if null_score >= MATE_THRESHOLD { beta } else { null_score };
                if td.stack.nmp_min_ply > 0 || depth < NMP_VERIFY_MIN_DEPTH {
                    return (pruned_score, None);
                }

                td.stack.nmp_min_ply = ply + 3 * u16::from(null_depth) / 4;
                let verified_score =
                    search_node::<CFG, false>(td, beta - 1, beta, null_depth, false, ply, last_critical_ply).0;
                td.stack.nmp_min_ply = 0;
                if td.stopped {
                    return (0, None);
                }

                if verified_score >= beta {
                    return (pruned_score, None);
                }
            }
        }
    }

    // ProbCut
    if selective
        && use_probcut
        && !in_singular
        && cut_node
        && !in_check
        && depth >= PROBCUT_MIN_DEPTH
        && !is_decisive(beta)
        && !is_decisive(static_eval)
    {
        let pc_margin: i32 = param!(PROBCUT_BETA_MARGIN);
        let pc_imp: i32 = param!(PROBCUT_IMPROVING_BONUS);
        let prob_beta = beta + pc_margin - pc_imp * i32::from(improving);
        let tt_allows_depth = entry
            .is_none_or(|e| e.depth < depth as i32 - 3 || (e.score != TtDepth::NONE_SCORE && e.score >= prob_beta));
        let gate_ok = match entry.filter(|e| e.score != TtDepth::NONE_SCORE) {
            Some(e) => e.score >= prob_beta && !is_decisive(e.score),
            None => static_eval >= beta,
        };

        if !tt_move.is_quiet() && tt_allows_depth && gate_ok {
            let see_threshold = prob_beta - static_eval;
            let prob_depth = depth - 4;
            let mut prob_picker = MainMovePicker::new_probcut(tt_move, see_threshold);

            while let Some(mv) = prob_picker.next(&td.board, td.history.as_deref(), true, ply_idx) {
                let moved_piece = td.board.moved_piece(mv);
                let hist = td.history.as_deref().map_or(0, |h| {
                    h.noisy_history.get(td.board.all_threats(), moved_piece, mv.to(), td.board.type_on(mv.capture_sq()))
                });
                if let Some(h) = td.history.as_deref_mut() {
                    h.continuation_history.remember(ply_idx, false, mv, moved_piece);
                }
                td.stack[ply_idx].mv = mv;
                td.stack[ply_idx].move_count = 1;
                td.stack[ply_idx].stat_score = hist;
                td.stack[ply_idx].reduction = 0;
                td.stack[ply_idx].creates_threat = false;
                td.stack[ply_idx].laterality = parent_laterality;

                td.make_move(mv);

                let mut score = -quiescence::<CFG, false>(td, -prob_beta, -prob_beta + 1, 0, ply + 1, Some(mv.to())).0;
                if !td.stopped && score >= prob_beta {
                    score = -search_node::<CFG, false>(
                        td,
                        -prob_beta,
                        -prob_beta + 1,
                        prob_depth,
                        !cut_node,
                        ply + 1,
                        last_critical_ply,
                    )
                    .0;
                }

                td.undo_move(mv);
                if td.stopped {
                    return (0, None);
                }

                if score >= prob_beta && !is_decisive(score) {
                    if let Some(t) = td.tt {
                        t.write(hash, depth as i32 - 3, raw_eval, score, Bound::Lower, mv, ply as isize, tt_pv, false);
                    }
                    return (score, Some(mv));
                }
            }
        }
    }

    // Internal Iterative Reduction (IIR)
    if selective
        && !in_singular
        && ((PV && use_root_iir) || (!PV && cut_node && use_iir))
        && reserves_tt_verification_ply(depth, tt_move.is_present(), entry)
    {
        depth -= 1;
    }

    let max_singular_ply = if td.root_depth == 0 { 128 } else { 2 * td.root_depth as u16 };
    let potential_singularity = selective
        && use_se
        && !in_singular
        && ply > 0
        && ply < max_singular_ply
        && depth >= SE_MIN_DEPTH
        && tt_move.is_present()
        && entry.is_some_and(|e| {
            e.depth >= depth as i32 - 3
                && matches!(e.bound, Bound::Lower | Bound::Exact)
                && e.score != TtDepth::NONE_SCORE
                && !is_decisive(e.score)
        });

    // Checked TT-capture cutoff
    if selective
        && use_checked_tt_cut
        && !in_singular
        && !PV
        && in_check
        && depth >= CHECKED_TT_CAPTURE_MIN_DEPTH
        && td.board.fiftymove_clock() < 90
        && !is_decisive(beta)
        && tt_move.is_capture()
        && entry.is_some_and(|e| {
            matches!(e.bound, Bound::Lower | Bound::Exact)
                && e.score != TtDepth::NONE_SCORE
                && !is_decisive(e.score)
                && e.score >= beta + CHECKED_TT_CAPTURE_MARGIN
                && e.depth >= depth as i32 - CHECKED_TT_CAPTURE_DEPTH_GAP
        })
    {
        return (beta + CHECKED_TT_CAPTURE_MARGIN, None);
    }

    let mut node_bias = compute_node_bias(
        PV,
        in_check,
        cut_node,
        tt_pv,
        improving,
        tt_move.is_capture(),
        parent_reduction,
        ply,
        last_critical_ply,
        parent_laterality,
    );
    if !PV && cut_node && tt_move.is_null() {
        node_bias += 600;
    } else if tt_pv && entry.is_some_and(|e| e.depth >= depth as i32) {
        node_bias -= 450;
    }

    let (killers, countermove) = if let Some(h) = td.history.as_deref() {
        (h.killers(ply_idx), h.countermove(prior_move))
    } else {
        ([Move::NULL; 2], Move::NULL)
    };

    let mut best_score = -INFINITY;
    let mut best_move = None;
    let mut bound = Bound::Upper;
    let mut move_count = 0usize;
    let mut quiet_moves = [Move::NULL; 32];
    let mut quiet_len = 0usize;
    let mut noisy_moves = [Move::NULL; 32];
    let mut noisy_len = 0usize;
    let mut skip_quiets = false;


    let mut picker = MainMovePicker::new(if selective { tt_move } else { Move::NULL }, false, killers, countermove);
    while let Some(mv) = picker.next(&td.board, td.history.as_deref(), skip_quiets, ply_idx) {
        if mv == excluded_move {
            continue;
        }
        let emitted_stage = picker.emitted_stage();
        move_count += 1;
        if ply == 0 && td.board.is_draw(0) {
            return (draw, Some(mv));
        }

        let moved_piece = td.board.moved_piece(mv);
        let is_quiet = mv.is_quiet();
        let creates_threat = selective && is_quiet && picker.creates_threat(&td.board, mv);
        let hist = if let Some(h) = td.history.as_deref() {
            if is_quiet {
                h.quiet_history.get(td.board.all_threats(), creates_threat, td.board.side_to_move(), mv)
                    + h.conthist(ply_idx, 1, moved_piece, mv.to())
                    + h.conthist(ply_idx, 2, moved_piece, mv.to())
            } else {
                h.noisy_history.get(td.board.all_threats(), moved_piece, mv.to(), td.board.type_on(mv.capture_sq()))
            }
        } else {
            0
        };

        // Depth-1 Multi-Threat Quiet Closure
        if selective
            && use_multi_threat_closure
            && !PV
            && ply > 0
            && !in_check
            && is_quiet
            && depth == 1
            && best_score > -MATE_THRESHOLD
            && !is_decisive(alpha)
            && static_eval < alpha
            && !entry.is_some_and(|e| matches!(e.bound, Bound::Lower | Bound::Exact))
            && has_multiple_lesser_threats(&td.board)
        {
            skip_quiets = true;
            if !td.board.gives_check(mv) {
                continue;
            }
        }

        // Late Move Pruning (LMP)
        if selective
            && use_lmp
            && !PV
            && ply > 0
            && !in_check
            && is_quiet
            && best_score > -MATE_THRESHOLD
            && !is_decisive(beta)
            && move_count >= lmp_limit(depth, improving)
        {
            skip_quiets = true;
        }

        // Main-loop Futility Pruning (FP)
        if selective
            && use_fp
            && !PV
            && ply > 0
            && !in_check
            && is_quiet
            && best_score > -MATE_THRESHOLD
            && !is_decisive(alpha)
        {
            let lmr_plies = lmr_table_term(depth, move_count) / LMR_SCALE;
            let fp_depth = (depth as i32 - lmr_plies).max(0);
            if fp_depth <= FP_MAX_DEPTH {
                let fp_base: i32 = param!(FP_BASE_MARGIN);
                let fp_dm: i32 = param!(FP_DEPTH_MARGIN);
                let fp_div: i32 = param!(FP_HIST_DIV).max(10);
                let hist_adj = (hist / fp_div).clamp(FP_HIST_MIN, FP_HIST_MAX);
                let margin = (fp_base + fp_dm * fp_depth + hist_adj).max(FP_MIN_MARGIN);
                if static_eval + margin <= alpha && !td.board.gives_check(mv) {
                    continue;
                }
            }
        }

        // Quiet-History Pruning (HP)
        if selective
            && use_hp
            && !PV
            && ply > 0
            && !in_check
            && is_quiet
            && depth <= HP_MAX_DEPTH
            && best_score > -MATE_THRESHOLD
        {
            let d = depth as i32;
            let hp_off: i32 = param!(HP_IMPROVING_OFFSET);
            let threshold = HP_DEPTH_SCALE * d * (d - 1).max(1) + hp_off * i32::from(improving);
            if hist < threshold && !td.board.gives_check(mv) {
                continue;
            }
        }

        // Main-loop SEE pruning
        if selective && use_see && ply > 0 && !in_check && best_score > -MATE_THRESHOLD {
            let cut_shift = usize::from(!PV && cut_node);
            let see_q_coeff: i32 = param!(SEE_QUIET_QUAD_COEFF);
            let see_n_coeff: i32 = param!(SEE_NOISY_DEPTH_COEFF);
            let threshold = if is_quiet {
                let lmr_plies = lmr_table_term(depth, move_count) / LMR_SCALE;
                let rank = (depth as i32 + hist / SEE_QUIET_HIST_DIV - lmr_plies).max(1);
                (see_q_coeff * rank * rank) >> cut_shift
            } else {
                ((see_n_coeff * depth as i32 - hist / SEE_NOISY_HIST_DIV) >> cut_shift).min(0)
            };
            if !td.board.see_ge(mv, threshold) {
                continue;
            }
        }

        // Singular Extensions (SE)
        let mut extension = 0i32;
        if potential_singularity
            && mv == tt_move
            && let Some(e) = &entry
        {
            let se_bm: i32 = param!(SE_BETA_MARGIN);
            let se_dbl: i32 = param!(SE_DOUBLE_GAP);
            let se_trp: i32 = param!(SE_TRIPLE_GAP);
            let score_cap = if td.nnue.is_some() { e.score } else { e.score.min(beta + se_bm) };
            let s_beta = (score_cap - depth as i32 * SE_DEPTH_MARGIN).max(-MATE_THRESHOLD + 1);
            let s_depth = ((9 * (depth as i32 - 1)) / 16).max(1) as u8;

            td.stack[ply_idx].excluded_move = mv;
            let verify = search_node::<CFG, false>(td, s_beta - 1, s_beta, s_depth, true, ply, last_critical_ply).0;
            td.stack[ply_idx].excluded_move = Move::NULL;
            if td.stopped {
                return (0, None);
            }
            if let Some(h) = td.history.as_deref_mut() {
                h.clear_child_killers(ply_idx);
            }

            if verify < s_beta {
                extension = if PV || tt_pv {
                    1
                } else {
                    1 + i32::from(verify < s_beta - se_dbl) + i32::from(verify < s_beta - se_trp)
                };
                if use_se_hindsight
                    && parent_reduction >= SE_HINDSIGHT_MIN_REDUCTION
                    && !parent_cut_node
                    && (depth as usize) < MAX_PLY_USIZE - 1
                {
                    depth += 1;
                }
            } else if verify >= beta && !is_decisive(verify) {
                return (verify, None);
            } else if e.score >= beta {
                extension = if PV { -1 } else if cut_node { -2 } else { -1 };
            } else if !PV && cut_node {
                extension = -2;
            }
        } else if selective
            && use_ldse
            && !PV
            && !in_singular
            && !in_check
            && cut_node
            && move_count == 1
            && (LDSE_MIN_DEPTH..=LDSE_MAX_DEPTH).contains(&depth)
            && static_eval <= alpha - LDSE_MARGIN
        {
            extension = 1;
        }

        if let Some(h) = td.history.as_deref_mut() {
            h.continuation_history.remember(ply_idx, in_check, mv, moved_piece);
        }
        td.stack[ply_idx].mv = mv;
        td.stack[ply_idx].move_count = move_count as u16;
        td.stack[ply_idx].stat_score = hist;
        td.stack[ply_idx].creates_threat = creates_threat;
        td.stack[ply_idx].laterality =
            parent_laterality + if move_count > 1 { (move_count.ilog2() as i32 - 1).max(0) } else { 0 };
        td.stack[ply_idx].cut_node = false;

        td.make_move(mv);
        let gives_check = td.board.in_check();
        let base_child_depth = depth as i32 - 1;
        let max_child_depth = (MAX_PLY_USIZE as i32 - 1 - ply as i32).clamp(0, i32::from(u8::MAX));
        let child_depth = (base_child_depth + extension).clamp(0, max_child_depth) as u8;

        let mut gate_child_depth = child_depth;
        let mut lmr_quotient = 0i32;

        let score = if !selective || move_count == 1 {
            td.stack[ply_idx].reduction = (base_child_depth - child_depth as i32) * LMR_SCALE;
            let res = -search_node::<CFG, PV>(
                td,
                -beta,
                -alpha,
                child_depth,
                !PV && !cut_node,
                ply + 1,
                if move_count == 1 { last_critical_ply } else { ply + 1 },
            )
            .0;
            td.stack[ply_idx].reduction = 0;
            res
        } else {
            let lmr_eligible = use_lmr && depth >= 2 && (is_quiet || !PV);
            let mut reduced_depth = child_depth;
            let mut quotient = 0;

            if lmr_eligible && child_depth >= 1 {
                let base_term = if is_quiet {
                    let tbl_scale: i32 = param!(LMR_TABLE_SCALE);
                    lmr_table_term(depth, move_count) * tbl_scale / LMR_TABLE_SCALE
                } else if emitted_stage == MainStage::BadNoisy {
                    param!(LMR_BAD_NOISY_BASE)
                } else {
                    param!(LMR_GOOD_NOISY_BASE)
                };

                let lmr_prio_b: i32 = param!(LMR_PRIORITY_QUIET_BONUS);
                let lmr_chk_b: i32 = param!(LMR_CHECK_BONUS);
                let lmr_thr_b: i32 = param!(LMR_THREAT_BONUS);
                let lmr_ex_p: i32 = param!(LMR_EXACT_BOUND_PENALTY);
                let lmr_cut_p: i32 = param!(LMR_CHILD_CUTOFF_PENALTY);
                let pv_relief = if PV && td.nnue.is_some() { 1_000 } else { 0 };
                let raw_reduction = base_term + node_bias
                    - pv_relief
                    - hist / LMR_HIST_DIV
                    - lmr_prio_b * (emitted_stage == MainStage::PriorityQuiet) as i32
                    - lmr_chk_b * gives_check as i32
                    - lmr_thr_b * creates_threat as i32
                    + lmr_ex_p * (bound == Bound::Exact) as i32
                    + lmr_cut_p
                        * (ply_idx + 1 < td.stack.len() && td.stack[ply_idx + 1].cutoff_count > 2) as i32;

                quotient = raw_reduction / LMR_SCALE;
                // Idea #32 (`NegExtMax` Path Bound, AsuraBox5Search.lean Theorem 4):
                // Do not stack negative-LMR extensions on consecutive plies (`parent_reduction >= 0`).
                let reduction_plies = if quotient < 0 {
                    if depth >= 3 && (!td.nnue.is_some() || parent_reduction >= 0) {
                        (quotient / 2).max(-2)
                    } else {
                        0
                    }
                } else {
                    quotient.min(child_depth as i32 - 1)
                };
                reduced_depth = (child_depth as i32 - reduction_plies).clamp(1, child_depth as i32 + 2) as u8;
            }

            let red = (child_depth as i32 - reduced_depth as i32) * LMR_SCALE;
            td.stack[ply_idx].reduction = red;
            td.stack[ply_idx].cut_node = red != 0 && !PV && cut_node;
            let mut scout = -search_node::<CFG, false>(td, -alpha - 1, -alpha, reduced_depth, true, ply + 1, ply + 1).0;
            td.stack[ply_idx].reduction = 0;
            td.stack[ply_idx].cut_node = false;

            if !td.stopped
                && is_quiet
                && (quotient > 0 || !lmr_eligible)
                && let Some(h) = td.history.as_deref_mut()
            {
                let bonus = if scout > alpha { SCOUT_HISTORY_BONUS } else { -SCOUT_HISTORY_BONUS };
                h.update_continuation_histories(ply_idx, moved_piece, mv.to(), bonus);
            }

            let mut retry_depth = child_depth;
            if !td.stopped && quotient > 0 && scout > alpha && reduced_depth < child_depth {
                retry_depth = plan_scout_retry(best_score, scout, child_depth, reduced_depth);
                if retry_depth > reduced_depth {
                    td.stack[ply_idx].reduction = (child_depth as i32 - retry_depth as i32) * LMR_SCALE;
                    scout = -search_node::<CFG, false>(
                        td,
                        -alpha - 1,
                        -alpha,
                        retry_depth,
                        PV || !cut_node,
                        ply + 1,
                        last_critical_ply,
                    )
                    .0;
                    td.stack[ply_idx].reduction = 0;
                }
            }

            gate_child_depth = retry_depth;
            lmr_quotient = quotient;

            if !td.stopped && PV && scout > alpha && beta > alpha + 1 {
                td.stack[ply_idx].reduction = (child_depth as i32 - retry_depth as i32) * LMR_SCALE;
                let res =
                    -search_node::<CFG, true>(td, -beta, -alpha, retry_depth, false, ply + 1, last_critical_ply).0;
                td.stack[ply_idx].reduction = 0;
                res
            } else {
                scout
            }
        };
        td.undo_move(mv);
        if td.stopped {
            return (0, None);
        }

        // Post-move late-quiet closure: after searching a move from the Quiet
        // stage, close the remaining quiet moves if static evaluation is still
        // far below alpha at shallow LMR-adjusted depth.
        let margin_depth = gate_child_depth as i32 - lmr_quotient;
        let lq_base: i32 = param!(LATE_QUIET_BASE_MARGIN);
        let lq_dm: i32 = param!(LATE_QUIET_DEPTH_MARGIN);
        if selective
            && use_lqc
            && (!PV || td.nnue.is_none())
            && ply > 0
            && !in_check
            && !gives_check
            && emitted_stage == MainStage::Quiet
            && margin_depth <= LATE_QUIET_MAX_DEPTH
            && score.max(best_score) > -MATE_THRESHOLD
            && !is_decisive(alpha)
            && static_eval < alpha - lq_base - lq_dm * margin_depth.max(0)
        {
            skip_quiets = true;
        }

        if score > best_score {
            if selective
                && PV
                && ply > 0
                && move_count > 1
                && use_alpha_reduce
                && depth >= ALPHA_REDUCE_MIN_DEPTH
                && score > alpha
                && score < beta
                && score > -MATE_THRESHOLD
            {
                depth -= 1;
            }
            best_score = score;
            best_move = Some(mv);
            if score > alpha {
                bound = Bound::Exact;
                if PV {
                    td.pv_table.update(ply_idx, mv);
                }
                if score >= beta {
                    bound = Bound::Lower;
                    td.stack[ply_idx].cutoff_count += 1;
                    break;
                }
                alpha = score;
                if selective
                    && PV
                    && mv != tt_move
                    && let Some(t) = td.tt
                {
                    t.write(hash, depth as i32, raw_eval, score, Bound::Lower, mv, ply as isize, true, false);
                }
            } else if move_count == 1 && PV {
                td.pv_table.update(ply_idx, mv);
            }
        }

        if mv.is_quiet() && quiet_len < 32 {
            quiet_moves[quiet_len] = mv;
            quiet_len += 1;
        } else if mv.is_noisy() && noisy_len < 32 {
            noisy_moves[noisy_len] = mv;
            noisy_len += 1;
        }
    }

    if move_count == 0 {
        if in_singular {
            return (alpha, None);
        }
        let score = if in_check { -MATE_SCORE + i32::from(ply) } else { draw_score(draw_jitter, td.nodes) };
        return (score, None);
    }

    if selective {
        if best_score >= beta
            && let Some(best_mv) = best_move
        {
            let hist_depth =
                depth as i32 + i32::from(use_clear_cutoff_bonus && best_score >= beta + CLEAR_CUTOFF_MARGIN);
            update_histories_on_best_move(
                td,
                ply_idx,
                hist_depth,
                cut_node,
                best_mv,
                best_score,
                beta,
                &quiet_moves[..quiet_len],
                &noisy_moves[..noisy_len],
            );
        }

        // Child fail-low rewards the parent move that refuted the current side.
        if ply > 0
            && bound == Bound::Upper
            && (cut_node || PV)
            && prior_move.is_present()
            && let Some(h) = td.history.as_deref_mut()
        {
            let d = depth as i32;
            let prior_threats = td.board.prior_threats();
            if prior_move.is_quiet() {
                let factor = 90
                    + (15 * parent_move_count as i32).min(225)
                    + 140 * (!in_check && best_score <= raw_eval - 50) as i32
                    + 300 * (parent_eval != TtDepth::NONE_SCORE && best_score <= -parent_eval - 70) as i32;
                let scaled_bonus = factor * (180 * d - 40).min(2_400) / 128;
                h.quiet_history.update(
                    prior_threats,
                    parent_creates_threat,
                    !td.board.side_to_move(),
                    prior_move,
                    scaled_bonus,
                );
                if ply >= 2 {
                    let bonus = (150 * d - 45).min(1_350);
                    h.continuation_history.update(
                        ply_idx - 1,
                        1,
                        td.board.piece_on(prior_move.to()),
                        prior_move.to(),
                        bonus,
                    );
                }
            } else if prior_move.is_noisy() {
                let captured_type = td.board.captured_piece().piece_type();
                let bonus = (50 * d).min(650);
                h.noisy_history.update(
                    prior_threats,
                    td.board.piece_on(prior_move.to()),
                    prior_move.to(),
                    captured_type,
                    bonus,
                );
            }
        }
    }

    let parent_tt_pv = if ply_idx > 0 { td.stack[ply_idx - 1].tt_pv } else { true };
    tt_pv |= ply > 0 && bound == Bound::Upper && move_count > 2 && (td.nnue.is_none() || parent_tt_pv);

    // At a fail-low node `best_move` is only the highest-scoring refuted move.
    let alpha_raiser = if bound == Bound::Upper { None } else { best_move };

    if selective
        && !in_singular
        && let Some(t) = td.tt
    {
        let store_mv = alpha_raiser.unwrap_or(Move::NULL);
        let discount_depth =
            if PV || !use_tt_store_discount { bound == Bound::Lower } else { (bound == Bound::Lower) != cut_node };
        let store_depth = (depth as i32 - i32::from(discount_depth)).max(1);
        t.write(hash, store_depth, raw_eval, best_score, bound, store_mv, ply as isize, tt_pv, PV);
    }

    if selective && use_corrhist && !in_singular {
        maybe_update_correction_history(
            td,
            ply_idx,
            depth as i32,
            in_check,
            alpha_raiser,
            bound,
            best_score,
            static_eval,
        );
    }

    (best_score, best_move)
}

#[allow(clippy::too_many_arguments)]
fn update_histories_on_best_move(
    td: &mut ThreadData<'_>, ply: usize, depth: i32, cut_node: bool, best_move: Move, best_score: i32, beta: i32,
    quiet_moves: &[Move], noisy_moves: &[Move],
) {
    let Some(history) = td.history.as_deref_mut() else { return };
    let board = &td.board;
    let prior_move = if ply > 0 { td.stack[ply - 1].mv } else { Move::NULL };
    let parent_move_count = if ply > 0 { td.stack[ply - 1].move_count as usize } else { 0 };
    let stm = board.side_to_move();
    let threats = board.all_threats();
    let pawn_key = board.pawn_key();

    let noisy_bonus = (NOISY_BONUS_SCALE * depth).min(NOISY_BONUS_CAP)
        - NOISY_BONUS_OFFSET
        - NOISY_BONUS_CUT_PENALTY * cut_node as i32;
    let noisy_malus = (NOISY_MALUS_SCALE * depth).min(NOISY_MALUS_CAP)
        - NOISY_MALUS_OFFSET
        - NOISY_MALUS_COUNT_STEP * noisy_moves.len() as i32;

    let quiet_bonus = (QUIET_BONUS_SCALE * depth).min(QUIET_BONUS_CAP)
        - QUIET_BONUS_OFFSET
        - QUIET_BONUS_CUT_PENALTY * cut_node as i32;
    let quiet_malus = (QUIET_MALUS_SCALE * depth).min(QUIET_MALUS_CAP)
        - QUIET_MALUS_OFFSET
        - QUIET_MALUS_COUNT_STEP * quiet_moves.len() as i32;

    let cont_bonus =
        (CONT_BONUS_SCALE * depth).min(CONT_BONUS_CAP) - CONT_BONUS_OFFSET - CONT_BONUS_CUT_PENALTY * cut_node as i32;
    let cont_malus = (CONT_MALUS_SCALE * depth).min(CONT_MALUS_CAP)
        - CONT_MALUS_OFFSET
        - CONT_MALUS_COUNT_STEP * quiet_moves.len() as i32;

    if best_move.is_noisy() {
        history.noisy_history.update(
            threats,
            board.moved_piece(best_move),
            best_move.to(),
            board.type_on(best_move.capture_sq()),
            noisy_bonus,
        );
    } else {
        if best_score >= beta {
            history.update_killer_and_countermove(ply, prior_move, best_move);
        }
        let best_piece = board.moved_piece(best_move);
        let best_creates_threat = crate::movepick::creates_threat_on_board(board, best_move);
        history.quiet_history.update(threats, best_creates_threat, stm, best_move, quiet_bonus);
        history.pawn_history.update(pawn_key, best_piece, best_move.to(), quiet_bonus);
        history.update_continuation_histories(ply, best_piece, best_move.to(), cont_bonus);

        for (i, &mv) in quiet_moves.iter().enumerate() {
            let denom = 1_000 + 45 * i as i32;
            let scale = 1_000_i32 * 1_000 / (denom * denom / 1_000);
            let piece = board.moved_piece(mv);
            let creates_threat = crate::movepick::creates_threat_on_board(board, mv);
            history.quiet_history.update(threats, creates_threat, stm, mv, -quiet_malus * scale / 1_000);
            history.pawn_history.update(pawn_key, piece, mv.to(), -quiet_malus * scale / 1_000);
            history.update_continuation_histories(ply, piece, mv.to(), -cont_malus * scale / 1_000);
        }
    }

    for &mv in noisy_moves {
        history.noisy_history.update(
            threats,
            board.moved_piece(mv),
            mv.to(),
            board.type_on(mv.capture_sq()),
            -noisy_malus,
        );
    }

    if ply > 0 && prior_move.is_quiet() && parent_move_count < 2 {
        let malus = (90 * depth - 50).min(900);
        let prior_piece = board.piece_on(prior_move.to());
        if prior_piece != Piece::None {
            history.update_continuation_histories(ply - 1, prior_piece, prior_move.to(), -malus);
        }
    }
}

const fn qs_futility_victim(pt: PieceType) -> i32 {
    match pt {
        PieceType::Pawn => 100,
        PieceType::Knight => 320,
        PieceType::Bishop => 330,
        PieceType::Rook => 500,
        PieceType::Queen => 900,
        PieceType::King => MATE_SCORE,
        PieceType::None => 0,
    }
}

fn quiescence<const CFG: u32, const PV: bool>(
    td: &mut ThreadData<'_>, mut alpha: i32, beta: i32, q_depth: i16, ply: u16, previous: Option<Square>,
) -> (i32, Move) {
    let draw_jitter = (CFG & CFG_DRAW_JITTER) != 0;
    let selective = (CFG & CFG_SELECTIVE) != 0;
    let use_qs_hp = (CFG & CFG_QS_HP) != 0;
    let use_qs_fp = (CFG & CFG_QS_FP) != 0;
    let use_qs_lmp = (CFG & CFG_QS_LMP) != 0;
    let use_qs_early_cut = (CFG & CFG_QS_EARLY_CUT) != 0;
    let use_qs_see = (CFG & CFG_QS_SEE) != 0;
    let use_qs_standpat = (CFG & CFG_QS_STANDPAT) != 0;
    let use_qs_bound_avg = (CFG & CFG_QS_BOUND_AVG) != 0;
    let use_corrhist = (CFG & CFG_CORRHIST) != 0;
    debug_assert!(-INFINITY <= alpha && alpha < beta && beta <= INFINITY);
    debug_assert!(ply <= MAX_PLY && q_depth <= 0);
    if PV {
        td.pv_table.clear(ply as usize);
    }
    if td.check_limits() {
        return (0, Move::NULL);
    }
    td.sel_depth = td.sel_depth.max(ply);
    let draw = draw_score(draw_jitter, td.nodes);
    if ply > 0 && alpha < draw && td.board.upcoming_repetition(ply as usize) {
        alpha = draw;
        if alpha >= beta {
            return (alpha, Move::NULL);
        }
    }

    let in_check = td.board.in_check();
    let is_draw = td.board.is_draw(ply as isize);
    if is_draw || ply >= MAX_PLY {
        if in_check && !td.board.has_legal_moves() {
            return (-MATE_SCORE + i32::from(ply), Move::NULL);
        }
        return (if is_draw || in_check { draw } else { td.evaluate().0 }, Move::NULL);
    }

    let hash = td.board.hash();
    let tt_depth = i32::from(q_depth.max(RECAPTURE_ONLY_DEPTH));
    let entry = if selective { td.tt_entry(ply) } else { None };
    let mut tt_move = Move::NULL;
    let mut tt_pv = PV;

    if let Some(entry) = &entry {
        tt_move = entry.mv;
        tt_pv |= entry.tt_pv;

        if entry.depth >= tt_depth
            && entry.score != TtDepth::NONE_SCORE
            && (!PV || !is_decisive(entry.score))
            && match entry.bound {
                Bound::Exact => true,
                Bound::Lower => entry.score >= beta,
                Bound::Upper => entry.score <= alpha,
                Bound::None => false,
            }
        {
            return (entry.score, Move::NULL);
        }
    }

    let raw_eval;
    let mut best_score;
    if in_check {
        raw_eval = TtDepth::NONE_SCORE;
        best_score = -INFINITY;
    } else {
        raw_eval = match &entry {
            Some(entry) if entry.raw_eval != TtDepth::NONE_SCORE => entry.raw_eval,
            _ => {
                let ev = td.evaluate().0;
                if selective
                    && entry.is_none()
                    && let Some(t) = td.tt
                {
                    t.write(
                        hash,
                        TtDepth::EVAL_ONLY,
                        ev,
                        TtDepth::NONE_SCORE,
                        Bound::None,
                        Move::NULL,
                        ply as isize,
                        tt_pv,
                        false,
                    );
                }
                ev
            }
        };
        best_score = correct_eval(td, selective && use_corrhist, raw_eval, ply as usize);

        if let Some(entry) = &entry
            && entry.depth >= tt_depth
            && entry.score != TtDepth::NONE_SCORE
            && (!PV || !is_decisive(entry.score))
            && match entry.bound {
                Bound::Exact => true,
                Bound::Lower => entry.score > best_score,
                Bound::Upper => entry.score < best_score,
                Bound::None => false,
            }
        {
            best_score = entry.score;
        }
    }

    if best_score >= beta {
        if selective && use_qs_standpat {
            let ret = if q_depth == 0 && !is_decisive(best_score) && !is_decisive(beta) {
                (beta + best_score) / 2
            } else {
                best_score
            };
            return (ret, Move::NULL);
        }
        if selective
            && entry.is_none()
            && let Some(t) = td.tt
        {
            t.write(hash, tt_depth, raw_eval, best_score, Bound::Lower, Move::NULL, ply as isize, tt_pv, false);
        }
        return (best_score, Move::NULL);
    }
    let stand_pat = best_score;
    alpha = alpha.max(best_score);

    let mut best_move = Move::NULL;
    let mut move_count = 0usize;
    let mut picker = QuiescenceMovePicker::new(if selective { tt_move } else { Move::NULL }, in_check, q_depth >= -1);
    while let Some(mv) = picker.next(
        &td.board,
        td.history.as_deref(),
        selective && in_check && best_score > -MATE_THRESHOLD,
        ply as usize,
    ) {
        move_count += 1;
        let moved_piece = td.board.moved_piece(mv);
        let recapture = mv.is_capture() && previous == Some(mv.capture_sq());
        if selective && !in_check && best_score > -MATE_THRESHOLD {
            if !recapture && !mv.is_promotion() && !td.board.gives_check(mv) {
                if q_depth <= RECAPTURE_ONLY_DEPTH {
                    continue;
                }
                if use_qs_lmp && mv.is_capture() && move_count > QS_LATE_CAPTURE_LIMIT && !td.board.see_ge(mv, 1) {
                    continue;
                }
                if mv.is_capture() {
                    let captured_type = td.board.type_on(mv.capture_sq());
                    let victim_val = qs_futility_victim(captured_type);
                    let attacker_val = qs_futility_victim(moved_piece.piece_type());
                    let qs_ec_m: i32 = param!(QS_EARLY_CUTOFF_MARGIN);
                    // Theorem 24: Under ATN-1 NNUE (`FullThreats` already in `raw_eval`), only allow early cut when none of our own pieces are en prise.
                    let safe_for_early_cut = !td.nnue.is_some()
                        || (td.board.all_threats() & td.board.colors(td.board.side_to_move())).is_empty();
                    if use_qs_early_cut
                        && safe_for_early_cut
                        && move_count == 1
                        && !is_decisive(beta)
                        && raw_eval + victim_val - attacker_val - qs_ec_m > beta
                        && td.history.as_deref().is_some_and(|h| {
                            h.noisy_history.get(td.board.all_threats(), moved_piece, mv.to(), captured_type) > 0
                        })
                    {
                        if let Some(t) = td.tt {
                            t.write(hash, tt_depth, raw_eval, beta, Bound::Lower, mv, ply as isize, tt_pv, false);
                        }
                        return (beta, Move::NULL);
                    }
                    if use_qs_fp {
                        let qs_fm: i32 = param!(QS_FUTILITY_MARGIN);
                        let qs_sfm: i32 = param!(QS_SEE_FUTILITY_MARGIN);
                        let margin = stand_pat + qs_fm;
                        let see_margin = stand_pat + qs_sfm;
                        let capture_margin = margin + victim_val;
                        if alpha >= capture_margin || (alpha >= see_margin && !td.board.see_ge(mv, 1)) {
                            continue;
                        }
                    }
                }
            }
            let qs_q_th: i32 = param!(QS_QUIET_HIST_THRESHOLD);
            if use_qs_hp
                && mv.is_quiet()
                && td
                    .history
                    .as_deref()
                    .is_some_and(|h| h.conthist(ply as usize, 1, moved_piece, mv.to()) < qs_q_th)
            {
                continue;
            }
            if use_qs_see {
                let qs_see_b: i32 = param!(QS_SEE_BASE);
                let threshold = if mv.is_noisy() {
                    let hist = td.history.as_deref().map_or(0, |h| {
                        h.noisy_history.get(
                            td.board.all_threats(),
                            moved_piece,
                            mv.to(),
                            td.board.type_on(mv.capture_sq()),
                        )
                    });
                    ((alpha - stand_pat) / QS_SEE_EVAL_DIV - qs_see_b - hist / QS_SEE_HIST_DIV)
                        .max(QS_SEE_NOISY_FLOOR)
                } else {
                    QS_SEE_QUIET_THRESHOLD
                };
                if !td.board.see_ge(mv, threshold) {
                    continue;
                }
            }
        }
        if let Some(h) = td.history.as_deref_mut() {
            h.continuation_history.remember(ply as usize, in_check, mv, moved_piece);
        }
        td.make_move(mv);
        let score = -quiescence::<CFG, PV>(td, -beta, -alpha, q_depth - 1, ply + 1, Some(mv.to())).0;
        td.undo_move(mv);
        if td.stopped {
            return (0, Move::NULL);
        }
        if score > best_score {
            best_score = score;
            if score > alpha {
                best_move = mv;
                if PV {
                    td.pv_table.update(ply as usize, mv);
                }
                if score >= beta {
                    break;
                }
                alpha = score;
            }
        }
    }

    if in_check && best_score == -INFINITY {
        return (-MATE_SCORE + i32::from(ply), Move::NULL);
    }

    if selective
        && best_score >= beta
        && best_move.is_noisy()
        && let Some(h) = td.history.as_deref_mut()
    {
        h.noisy_history.update(
            td.board.all_threats(),
            td.board.moved_piece(best_move),
            best_move.to(),
            td.board.type_on(best_move.capture_sq()),
            100,
        );
    }

    let bound = if best_score >= beta { Bound::Lower } else { Bound::Upper };
    if selective && use_qs_bound_avg {
        if best_score > beta && !is_decisive(best_score) && !is_decisive(beta) {
            let cutoff = (beta + best_score) / 2;
            best_score = (best_score + cutoff) / 2;
        } else if in_check && best_score < alpha && !is_decisive(best_score) && !is_decisive(alpha) {
            best_score = (alpha + best_score) / 2;
        }
    }

    if selective && let Some(t) = td.tt {
        t.write(hash, tt_depth, raw_eval, best_score, bound, best_move, ply as isize, tt_pv, false);
    }

    (best_score, best_move)
}

#[inline]
fn correct_eval(td: &ThreadData<'_>, use_corrhist: bool, raw_eval: i32, ply: usize) -> i32 {
    // Keep this endgame neutral even on a TT hit or with nonzero correction history.
    // Only the static estimate is overridden; a searched mate score is not.
    if td.board.is_two_knights_vs_king() {
        return 0;
    }
    let mut eval = if td.nnue.is_some() {
        raw_eval * (200 - td.board.fiftymove_clock().min(100) as i32) / 200
    } else {
        raw_eval
    };
    if !use_corrhist {
        return eval;
    }
    if let Some(h) = td.history.as_deref() {
        eval += h.eval_correction(&td.board, ply);
    }
    eval.clamp(-MATE_THRESHOLD + 1, MATE_THRESHOLD - 1)
}

#[allow(clippy::too_many_arguments)]
fn maybe_update_correction_history(
    td: &mut ThreadData<'_>, ply: usize, depth: i32, in_check: bool, alpha_raiser: Option<Move>, bound: Bound,
    best_score: i32, static_eval: i32,
) {
    if in_check
        || alpha_raiser.is_some_and(|mv| mv.is_noisy())
        || is_decisive(best_score)
        || !match bound {
            Bound::Exact => true,
            Bound::Lower => best_score > static_eval,
            Bound::Upper => best_score < static_eval,
            Bound::None => false,
        }
    {
        return;
    }
    let Some(h) = td.history.as_deref_mut() else {
        return;
    };
    let bonus =
        ((best_score - static_eval) * depth / CORRHIST_BONUS_DIV).clamp(-CORRHIST_MAX_BONUS, CORRHIST_MAX_BONUS);
    h.update_correction_history(&td.board, ply, bonus);
}

#[inline]
fn has_multiple_lesser_threats(board: &Board) -> bool {
    let own = board.colors(board.side_to_move());
    let pawn_threats = board.piece_threats(PieceType::Pawn);
    let minor_threats = pawn_threats | board.piece_threats(PieceType::Knight) | board.piece_threats(PieceType::Bishop);
    let rook_threats = minor_threats | board.piece_threats(PieceType::Rook);
    let minors = board.pieces(PieceType::Knight) | board.pieces(PieceType::Bishop);
    let rooks = board.pieces(PieceType::Rook);
    let queens = board.pieces(PieceType::Queen);
    let threatened = own & ((minors & pawn_threats) | (rooks & minor_threats) | (queens & rook_threats));
    threatened.count() > 1
}

const fn draw_score(draw_jitter: bool, nodes: u64) -> i32 {
    if draw_jitter { (nodes % 5) as i32 - 2 } else { 0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::MoveKind;

    #[test]
    fn root_iir_reduces_effective_depth_when_tt_is_shallow_or_work_item_missing() {
        let pos = Board::starting_position();
        let legal_work_item = pos.generate_all_moves()[0];
        let illegal_work_item = Move::new(Square::A1, Square::H8, MoveKind::Normal);

        // 1. Cold/missing TT entry at depth 4: Root IIR reduces effective depth from 4 to 3.
        let tt_on = TranspositionTable::new(1);
        let mut hist_on = HistoryTables::default();
        let mut td_on = ThreadData::new(&pos, Some(&tt_on), Some(&mut hist_on));
        td_on.root_moves = RootMoves::new(&pos);
        td_on.root_moves.begin_depth_iteration(4);
        let _ = search_root::<{ CFG_ALL_SELECTIVE & !CFG_ALPHA_REDUCE }>(
            &mut td_on,
            -INFINITY,
            INFINITY,
            4,
            0,
            legal_work_item,
        );
        assert_eq!(tt_on.read(pos.hash(), 0, 0).unwrap().depth, 3);

        let tt_off = TranspositionTable::new(1);
        let mut hist_off = HistoryTables::default();
        let mut td_off = ThreadData::new(&pos, Some(&tt_off), Some(&mut hist_off));
        td_off.root_moves = RootMoves::new(&pos);
        td_off.root_moves.begin_depth_iteration(4);
        let _ = search_root::<{ CFG_ALL_SELECTIVE & !CFG_ROOT_IIR & !CFG_ALPHA_REDUCE }>(
            &mut td_off,
            -INFINITY,
            INFINITY,
            4,
            0,
            legal_work_item,
        );
        assert_eq!(tt_off.read(pos.hash(), 0, 0).unwrap().depth, 4);
        assert!(td_on.nodes < td_off.nodes);

        // 2. Sufficiently deep TT entry (depth = 1, 1 + 4 >= 5) with legal work_item: Root IIR does not reduce.
        let tt_deep = TranspositionTable::new(1);
        tt_deep.write(pos.hash(), 1, 0, 0, Bound::Exact, legal_work_item, 0, true, true);
        let mut hist_deep = HistoryTables::default();
        let mut td_deep = ThreadData::new(&pos, Some(&tt_deep), Some(&mut hist_deep));
        td_deep.root_moves = RootMoves::new(&pos);
        td_deep.root_moves.begin_depth_iteration(5);
        let _ = search_root::<{ CFG_ALL_SELECTIVE & !CFG_ALPHA_REDUCE }>(
            &mut td_deep,
            -INFINITY,
            INFINITY,
            5,
            0,
            legal_work_item,
        );
        assert_eq!(tt_deep.read(pos.hash(), 0, 0).unwrap().depth, 5);

        // 3. Even with a deep TT entry (depth = 4), an absent or illegal work_item triggers Root IIR (5 -> 4).
        let tt_no_work = TranspositionTable::new(1);
        tt_no_work.write(pos.hash(), 4, 0, 0, Bound::Exact, legal_work_item, 0, true, true);
        let mut hist_no_work = HistoryTables::default();
        let mut td_no_work = ThreadData::new(&pos, Some(&tt_no_work), Some(&mut hist_no_work));
        td_no_work.root_moves = RootMoves::new(&pos);
        td_no_work.root_moves.begin_depth_iteration(5);
        let _ = search_root::<{ CFG_ALL_SELECTIVE & !CFG_ALPHA_REDUCE }>(
            &mut td_no_work,
            -INFINITY,
            INFINITY,
            5,
            0,
            illegal_work_item,
        );
        assert_eq!(tt_no_work.read(pos.hash(), 0, 0).unwrap().depth, 4);
    }

    #[test]
    fn pv_node_iir_reduces_depth_independently_of_search_root() {
        let pos = Board::starting_position();
        let legal_mv = pos.generate_all_moves()[0];

        // 1. Interior PV node (ply = 1) with missing TT entry at depth 4: PV IIR reduces depth from 4 to 3.
        let tt_on = TranspositionTable::new(1);
        let mut hist_on = HistoryTables::default();
        let mut td_on = ThreadData::new(&pos, Some(&tt_on), Some(&mut hist_on));
        let _ = search_node::<{ CFG_ALL_SELECTIVE & !CFG_ALPHA_REDUCE }, true>(
            &mut td_on, -INFINITY, INFINITY, 4, false, 1, 0,
        );
        assert_eq!(tt_on.read(pos.hash(), 0, 1).unwrap().depth, 3);

        let tt_off = TranspositionTable::new(1);
        let mut hist_off = HistoryTables::default();
        let mut td_off = ThreadData::new(&pos, Some(&tt_off), Some(&mut hist_off));
        let _ = search_node::<{ CFG_ALL_SELECTIVE & !CFG_ROOT_IIR & !CFG_ALPHA_REDUCE }, true>(
            &mut td_off,
            -INFINITY,
            INFINITY,
            4,
            false,
            1,
            0,
        );
        assert_eq!(tt_off.read(pos.hash(), 0, 1).unwrap().depth, 4);
        assert!(td_on.nodes < td_off.nodes);

        // 2. Interior PV node with deep TT entry (depth = 1, 1 + 4 >= 5) and legal tt_move: PV IIR does not reduce.
        let tt_deep = TranspositionTable::new(1);
        tt_deep.write(pos.hash(), 1, 0, 0, Bound::Exact, legal_mv, 1, true, true);
        let mut hist_deep = HistoryTables::default();
        let mut td_deep = ThreadData::new(&pos, Some(&tt_deep), Some(&mut hist_deep));
        let _ = search_node::<{ CFG_ALL_SELECTIVE & !CFG_ALPHA_REDUCE }, true>(
            &mut td_deep,
            -INFINITY,
            INFINITY,
            5,
            false,
            1,
            0,
        );
        assert_eq!(tt_deep.read(pos.hash(), 0, 1).unwrap().depth, 5);
    }

    #[test]
    fn qs_standpat_fail_high_damps_at_qdepth_zero_and_preserves_eval_only_tt_entry() {
        // White has a Queen (+900 cp).
        let pos = Board::from_fen("7k/7p/8/8/2Q5/8/7P/7K w - - 0 1").unwrap();

        // 1. At q_depth == 0 with beta = 300 and raw_eval = 900:
        //    Returns damped (300 + 900) / 2 = 600 and leaves the TT entry as EVAL_ONLY (Bound::None).
        let tt_q0 = TranspositionTable::new(1);
        let mut hist_q0 = HistoryTables::default();
        let mut td_q0 = ThreadData::new(&pos, Some(&tt_q0), Some(&mut hist_q0));
        let (score_q0, mv_q0) = quiescence::<CFG_ALL_SELECTIVE, false>(&mut td_q0, 299, 300, 0, 1, None);
        assert_eq!(score_q0, 600);
        assert_eq!(mv_q0, Move::NULL);
        let entry_q0 = tt_q0.read(pos.hash(), 0, 1).unwrap();
        assert_eq!(entry_q0.depth, TtDepth::EVAL_ONLY);
        assert_eq!(entry_q0.bound, Bound::None);
        assert_eq!(entry_q0.raw_eval, 900);

        // 2. At q_depth == -1 (deeper QS ply) with beta = 300 and raw_eval = 900:
        //    Returns undamped 900.
        let tt_q1 = TranspositionTable::new(1);
        let mut hist_q1 = HistoryTables::default();
        let mut td_q1 = ThreadData::new(&pos, Some(&tt_q1), Some(&mut hist_q1));
        let (score_q1, _) = quiescence::<CFG_ALL_SELECTIVE, false>(&mut td_q1, 299, 300, -1, 2, None);
        assert_eq!(score_q1, 900);

        // 3. When CFG_QS_STANDPAT is disabled, q_depth == 0 returns undamped 900 and writes Bound::Lower.
        let tt_off = TranspositionTable::new(1);
        let mut hist_off = HistoryTables::default();
        let mut td_off = ThreadData::new(&pos, Some(&tt_off), Some(&mut hist_off));
        let (score_off, _) =
            quiescence::<{ CFG_ALL_SELECTIVE & !CFG_QS_STANDPAT }, false>(&mut td_off, 299, 300, 0, 1, None);
        assert_eq!(score_off, 900);
        assert_eq!(tt_off.read(pos.hash(), 0, 1).unwrap().bound, Bound::Lower);
    }

    #[test]
    fn qs_post_loop_bound_averaging_damps_fail_high_and_fail_low_scores() {
        // 1. Post-loop fail-high (best_score > beta):
        //    White starts at raw_eval = 0 (Rook vs Rook) and captures 1. Ra1xa8.
        //    With alpha = 99, beta = 100: the child at ply 2 (alpha = -100, raw_eval = -500)
        //    damps its fail-low to (-100 + -500) / 2 = -300, so 1. Ra1xa8 returns +300 > beta.
        //    Then ply 1 damps its fail-high: cutoff = (100 + 300) / 2 = 200; (300 + 200) / 2 = 250.
        let fh_pos = Board::from_fen("r6k/8/8/8/8/8/8/R6K w - - 0 1").unwrap();
        let tt_fh = TranspositionTable::new(1);
        let mut hist_fh = HistoryTables::default();
        let mut td_fh = ThreadData::new(&fh_pos, Some(&tt_fh), Some(&mut hist_fh));
        let (score_fh, mv_fh) = quiescence::<CFG_ALL_SELECTIVE, false>(&mut td_fh, 99, 100, 0, 1, None);
        assert_eq!(score_fh, 250);
        assert_ne!(mv_fh, Move::NULL);
        let entry_fh = tt_fh.read(fh_pos.hash(), 0, 1).unwrap();
        assert_eq!(entry_fh.bound, Bound::Lower);
        assert_eq!(entry_fh.score, 250);

        // When CFG_QS_BOUND_AVG is disabled, returns undamped 500.
        let tt_fh_off = TranspositionTable::new(1);
        let mut hist_fh_off = HistoryTables::default();
        let mut td_fh_off = ThreadData::new(&fh_pos, Some(&tt_fh_off), Some(&mut hist_fh_off));
        let (score_fh_off, _) =
            quiescence::<{ CFG_ALL_SELECTIVE & !CFG_QS_BOUND_AVG }, false>(&mut td_fh_off, 99, 100, 0, 1, None);
        assert_eq!(score_fh_off, 500);

        // 2. Post-loop in-check fail-low (in_check && best_score < alpha):
        //    White is in check from Black's Rook on h2 (raw_eval = -500) and evades
        //    check (best_score = 0 after 1. Kh1xh2) below alpha = 200, beta = 201;
        //    damped = (200 + 0) / 2 = 100 (Bound::Upper).
        let fl_pos = Board::from_fen("7k/8/8/8/8/8/7r/7K w - - 0 1").unwrap();
        let tt_fl = TranspositionTable::new(1);
        let mut hist_fl = HistoryTables::default();
        let mut td_fl = ThreadData::new(&fl_pos, Some(&tt_fl), Some(&mut hist_fl));
        let (score_fl, mv_fl) = quiescence::<CFG_ALL_SELECTIVE, false>(&mut td_fl, 200, 201, 0, 1, None);
        assert_eq!(score_fl, 100);
        assert_eq!(mv_fl, Move::NULL);
        let entry_fl = tt_fl.read(fl_pos.hash(), 0, 1).unwrap();
        assert_eq!(entry_fl.bound, Bound::Upper);
        assert_eq!(entry_fl.score, 100);
    }

    #[test]
    fn hindsight_depth_adjustment_extends_and_reduces_based_on_parent_eval_delta() {
        let pos = Board::starting_position();
        let quiet_mv = pos.generate_all_moves()[0];

        // 1. Hindsight extension (depth += 1):
        //    parent_reduction = 2_000 (>= HINDSIGHT_EXT_MIN_REDUCTION), prior_move is quiet,
        //    static_eval (0) + parent_eval (-100) = -100 < 0, and static_eval (0) < alpha (500).
        //    depth = 3 is extended to 4 (> RAZOR_MAX_DEPTH), storing depth 4 on fail-low.
        let tt_ext = TranspositionTable::new(1);
        let mut hist_ext = HistoryTables::default();
        let mut td_ext = ThreadData::new(&pos, Some(&tt_ext), Some(&mut hist_ext));
        td_ext.stack[0].mv = quiet_mv;
        td_ext.stack[0].static_eval = -100;
        td_ext.stack[0].reduction = 2_000;
        td_ext.make_move(quiet_mv);
        let child_hash = td_ext.board.hash();
        let _ = search_node::<CFG_ALL_SELECTIVE, false>(&mut td_ext, 500, 501, 3, false, 1, 0);
        assert_eq!(tt_ext.read(child_hash, 0, 1).unwrap().depth, 4);

        // 2. Hindsight reduction (depth -= 1):
        //    parent_reduction = 1_000 (> 0), !tt_pv, depth = 5 >= 2, and
        //    static_eval (0) + parent_eval (150) = 150 > HINDSIGHT_REDUCTION_MARGIN (100).
        //    depth = 5 is reduced to 4 (> RAZOR_MAX_DEPTH), storing depth 4 on fail-low.
        let tt_red = TranspositionTable::new(1);
        let mut hist_red = HistoryTables::default();
        let mut td_red = ThreadData::new(&pos, Some(&tt_red), Some(&mut hist_red));
        td_red.stack[0].mv = quiet_mv;
        td_red.stack[0].static_eval = 150;
        td_red.stack[0].reduction = 1_000;
        td_red.make_move(quiet_mv);
        let _ = search_node::<CFG_ALL_SELECTIVE, false>(&mut td_red, 500, 501, 5, false, 1, 0);
        assert_eq!(tt_red.read(child_hash, 0, 1).unwrap().depth, 4);
    }

    #[test]
    fn singular_verification_reuses_correction_once_without_changing_the_parent_eval() {
        use crate::nnue::{ModelParameters, NetworkState};
        use std::sync::Arc;

        let pos = Board::from_fen("7k/8/8/8/8/2p5/p1p5/K7 w - - 0 1").unwrap();
        let moves = pos.generate_all_moves();
        assert_eq!(moves.len(), 1);
        let mut params = ModelParameters::new_zeroed();
        for stack in &mut params.stacks {
            stack.fc3_biases[0] = -4096; // Exactly -150 cp before correction.
        }
        let net = NetworkState::new(Arc::new(params));
        for nnue in [None, Some(net)] {
            let tt = TranspositionTable::new(1);
            let mut hist = HistoryTables::default();
            hist.prepare_search(&pos);
            for _ in 0..20 {
                hist.update_correction_history(&pos, 1, 256);
            }
            let mut td = ThreadData::with_time_manager_and_nnue(
                &pos,
                TimeManager::new(Limits::Depth(6), 1, 0),
                Some(&tt),
                Some(&mut hist),
                nnue,
            );
            let raw = td.evaluate().0;
            let correction = td.history.as_deref().unwrap().eval_correction(&pos, 1);
            assert!(correction > 0);
            tt.write(pos.hash(), 5, raw, raw, Bound::Lower, moves[0], 1, false, false);

            search_node::<CFG_ALL_SELECTIVE, false>(&mut td, 2000, 2001, 6, false, 1, 0);

            assert!(td.board == pos);
            assert_eq!(td.nodes, 2, "the node and its excluded-move verification must both run");
            assert_eq!(td.stack[1].static_eval, raw + correction);
            assert!(td.stack[1].excluded_move.is_null());
        }
    }

    #[test]
    fn singular_verification_keeps_the_nodes_tt_pv_flag() {
        let pos = Board::from_fen("7k/8/8/8/8/2p5/p1p5/K7 w - - 0 1").unwrap();
        let only_move = pos.generate_all_moves()[0];
        let tt = TranspositionTable::new(1);
        let mut hist = HistoryTables::default();
        let mut td = ThreadData::with_time_manager_and_nnue(
            &pos,
            TimeManager::new(Limits::Depth(6), 1, 0),
            Some(&tt),
            Some(&mut hist),
            None,
        );
        let raw = td.evaluate().0;
        // The TT marks this non-PV node as having been on a PV line.
        tt.write(pos.hash(), 5, raw, raw, Bound::Lower, only_move, 1, true, false);

        search_node::<CFG_ALL_SELECTIVE, false>(&mut td, 2000, 2001, 6, false, 1, 0);

        assert_eq!(td.nodes, 2, "the node and its excluded-move verification must both run");
        assert!(td.stack[1].tt_pv, "the verification search reset the node's tt_pv flag");
    }

    #[test]
    fn correction_history_learns_without_an_alpha_raiser_but_not_from_a_noisy_one() {
        let pos = Board::from_fen("rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2").unwrap();
        let capture = Move::new(Square::E4, Square::D5, MoveKind::Capture);
        let mut hist = HistoryTables::default();
        hist.prepare_search(&pos);
        let mut td = ThreadData::new(&pos, None, Some(&mut hist));
        let correction = |td: &ThreadData<'_>| td.history.as_deref().unwrap().eval_correction(&pos, 0);

        // A fail-low node whose search score fell below its static eval teaches a negative correction.
        maybe_update_correction_history(&mut td, 0, 8, false, None, Bound::Upper, -200, 0);
        let learned = correction(&td);
        assert!(learned < 0);

        // A capture that raised alpha explains its own score, so the correction is left alone.
        maybe_update_correction_history(&mut td, 0, 8, false, Some(capture), Bound::Lower, 300, 0);
        assert_eq!(correction(&td), learned);
    }

    #[test]
    fn correction_history_adjusts_static_eval_while_keeping_tt_raw_eval_uncorrected() {
        let pos = Board::starting_position();
        let tt = TranspositionTable::new(1);
        let mut hist = HistoryTables::default();
        hist.prepare_search(&pos);
        for _ in 0..20 {
            hist.update_correction_history(&pos, 0, 256);
        }
        let expected_corr = hist.eval_correction(&pos, 0);
        assert!(expected_corr > 0);

        let mut td = ThreadData::new(&pos, Some(&tt), Some(&mut hist));
        let _ = search_node::<CFG_ALL_SELECTIVE, true>(&mut td, -INFINITY, INFINITY, 1, false, 1, 0);

        // Stack static_eval receives the corrected evaluation, while TT raw_eval remains uncorrected (0).
        assert_eq!(td.stack[1].static_eval, expected_corr);
        assert_eq!(tt.read(pos.hash(), 0, 1).unwrap().raw_eval, 0);
    }

    #[test]
    fn se_hindsight_depth_boost_increments_depth_when_parent_heavily_reduced_non_cut() {
        // After Black plays 1... Kh5-g5, White at ply 1 has a unique winning capture
        // 2. Ra1xa8 (+500 cp); if excluded, Black's Ra8 escapes or trades so verify <= 0.
        let root_pos = Board::from_fen("r7/8/6p1/7k/8/6P1/8/R6K b - - 0 1").unwrap();
        let h5g5 = Move::new(Square::H5, Square::G5, MoveKind::Normal);
        let a1a8 = Move::new(Square::A1, Square::A8, MoveKind::Capture);

        // 1. With parent_reduction = 3_000 (>= SE_HINDSIGHT_MIN_REDUCTION) and parent_cut_node = false:
        //    When a1a8 is verified singular at depth 6 (with alpha = 2_000, beta = 2_001 so the node
        //    completes with Bound::Upper), SE hindsight boosts depth from 6 to 7.
        let tt_on = TranspositionTable::new(1);
        let mut hist_on = HistoryTables::default();
        let mut td_on = ThreadData::new(&root_pos, Some(&tt_on), Some(&mut hist_on));
        td_on.stack[0].mv = h5g5;
        td_on.stack[0].static_eval = 0;
        td_on.stack[0].reduction = 3_000;
        td_on.stack[0].cut_node = false;
        td_on.make_move(h5g5);
        let child_hash = td_on.board.hash();
        tt_on.write(child_hash, 5, 0, 400, Bound::Lower, a1a8, 1, false, false);
        let _ = search_node::<{ CFG_ALL_SELECTIVE & !CFG_HINDSIGHT }, false>(&mut td_on, 2_000, 2_001, 6, false, 1, 0);
        assert_eq!(tt_on.read(child_hash, 0, 1).unwrap().depth, 7);

        // 2. When parent_cut_node = true, SE hindsight does not boost depth (stays 6).
        let tt_cut = TranspositionTable::new(1);
        let mut hist_cut = HistoryTables::default();
        let mut td_cut = ThreadData::new(&root_pos, Some(&tt_cut), Some(&mut hist_cut));
        td_cut.stack[0].mv = h5g5;
        td_cut.stack[0].static_eval = 0;
        td_cut.stack[0].reduction = 3_000;
        td_cut.stack[0].cut_node = true;
        td_cut.make_move(h5g5);
        tt_cut.write(child_hash, 5, 0, 400, Bound::Lower, a1a8, 1, false, false);
        let _ = search_node::<{ CFG_ALL_SELECTIVE & !CFG_HINDSIGHT }, false>(&mut td_cut, 2_000, 2_001, 6, false, 1, 0);
        assert_eq!(tt_cut.read(child_hash, 0, 1).unwrap().depth, 6);
    }

    #[test]
    fn post_alpha_raise_depth_reduction_decrements_root_and_pv_effective_depth() {
        // White has a quiet move 1. Kh1-g1 (Move 1 via TT/work_item, scoring <= 0)
        // and a winning capture 1. Ra1xa8 (Move 2, scoring +500), which overturns
        // Move 1 at move_count == 2 and raises alpha inside (-INFINITY, INFINITY).
        let pos = Board::from_fen("r7/8/6p1/7k/8/6P1/8/R6K w - - 0 1").unwrap();
        let quiet_mv = Move::new(Square::H1, Square::G1, MoveKind::Normal);

        // 1. At search_root (with warm TT so Root IIR does not fire): Move 2 (Ra1xa8)
        //    overturns Move 1 (Kh1-g1) and raises alpha, reducing root_effective_depth from 8 to 7.
        let tt_root = TranspositionTable::new(1);
        tt_root.write(pos.hash(), 7, 0, 0, Bound::Exact, quiet_mv, 0, true, true);
        let mut hist_root = HistoryTables::default();
        let mut td_root = ThreadData::new(&pos, Some(&tt_root), Some(&mut hist_root));
        td_root.root_moves = RootMoves::new(&pos);
        td_root.root_moves.begin_depth_iteration(8);
        let _ = search_root::<CFG_ALL_SELECTIVE>(&mut td_root, -INFINITY, INFINITY, 8, 0, quiet_mv);
        assert_eq!(tt_root.read(pos.hash(), 0, 0).unwrap().depth, 7);

        // 2. At interior PV node (with warm TT so PV IIR does not fire): Move 2 (Ra1xa8)
        //    overturns Move 1 (Kh1-g1) and raises alpha, reducing depth from 8 to 7.
        let tt_pv = TranspositionTable::new(1);
        tt_pv.write(pos.hash(), 7, 0, 0, Bound::Exact, quiet_mv, 1, true, true);
        let mut hist_pv = HistoryTables::default();
        let mut td_pv = ThreadData::new(&pos, Some(&tt_pv), Some(&mut hist_pv));
        let _ = search_node::<CFG_ALL_SELECTIVE, true>(&mut td_pv, -INFINITY, INFINITY, 8, false, 1, 0);
        assert_eq!(tt_pv.read(pos.hash(), 0, 1).unwrap().depth, 7);
    }

    #[test]
    fn clear_cutoff_bonus_strengthens_quiet_and_noisy_history_updates() {
        // White has a winning capture 1. Ra1xa8 (+500 cp).
        // With beta = 100, best_score >= beta + CLEAR_CUTOFF_MARGIN (50) is true,
        // so CFG_CLEAR_CUTOFF_BONUS increments hist_depth from 2 to 3.
        let pos = Board::from_fen("r7/8/6p1/7k/8/6P1/8/R6K w - - 0 1").unwrap();

        let tt_on = TranspositionTable::new(1);
        let mut hist_on = HistoryTables::default();
        let mut td_on = ThreadData::new(&pos, Some(&tt_on), Some(&mut hist_on));
        let _ = search_node::<CFG_ALL_SELECTIVE, false>(&mut td_on, 99, 100, 2, false, 1, 0);
        drop(td_on);
        let score_on = hist_on.noisy_history.get(pos.all_threats(), Piece::WhiteRook, Square::A8, PieceType::Rook);

        let tt_off = TranspositionTable::new(1);
        let mut hist_off = HistoryTables::default();
        let mut td_off = ThreadData::new(&pos, Some(&tt_off), Some(&mut hist_off));
        let _ =
            search_node::<{ CFG_ALL_SELECTIVE & !CFG_CLEAR_CUTOFF_BONUS }, false>(&mut td_off, 99, 100, 2, false, 1, 0);
        drop(td_off);
        let score_off = hist_off.noisy_history.get(pos.all_threats(), Piece::WhiteRook, Square::A8, PieceType::Rook);
        assert!(score_on > score_off, "expected clear-cutoff noisy bonus {} > {}", score_on, score_off);
    }

    #[test]
    fn tt_store_depth_discounts_unexpected_bounds_on_cut_and_all_nodes() {
        let pos = Board::from_fen("r7/8/6p1/7k/8/6P1/8/R6K w - - 0 1").unwrap();

        // 1. Cut-node (cut_node = true) failing low (Bound::Upper, alpha = 2_000, beta = 2_001):
        //    Unexpected bound at cut-node is discounted by 1 (depth 4 -> store_depth 3).
        let tt_cut_fl = TranspositionTable::new(1);
        let mut hist_cut_fl = HistoryTables::default();
        let mut td_cut_fl = ThreadData::new(&pos, Some(&tt_cut_fl), Some(&mut hist_cut_fl));
        let _ = search_node::<{ CFG_ALL_SELECTIVE & !CFG_IIR }, false>(&mut td_cut_fl, 2_000, 2_001, 4, true, 1, 0);
        let e_cut_fl = tt_cut_fl.read(pos.hash(), 0, 1).unwrap();
        assert_eq!(e_cut_fl.bound, Bound::Upper);
        assert_eq!(e_cut_fl.depth, 3);

        // 2. Cut-node (cut_node = true) failing high (Bound::Lower, alpha = 99, beta = 100):
        //    Expected bound at cut-node keeps full depth (depth 4 -> store_depth 4).
        let tt_cut_fh = TranspositionTable::new(1);
        let mut hist_cut_fh = HistoryTables::default();
        let mut td_cut_fh = ThreadData::new(&pos, Some(&tt_cut_fh), Some(&mut hist_cut_fh));
        let _ = search_node::<{ CFG_ALL_SELECTIVE & !CFG_IIR }, false>(&mut td_cut_fh, 99, 100, 4, true, 1, 0);
        let e_cut_fh = tt_cut_fh.read(pos.hash(), 0, 1).unwrap();
        assert_eq!(e_cut_fh.bound, Bound::Lower);
        assert_eq!(e_cut_fh.depth, 4);
    }

    #[test]
    fn depth_one_multi_threat_closure_prunes_quiets_when_two_pieces_threatened_by_lesser() {
        // White has two Knights (c3, f3) both attacked by Black Pawns (b4, e4) and no captures.
        // At depth = 1 (!PV, ply = 1) with static_eval = 540 and alpha = 600:
        // Move 1 sets best_score > -MATE_THRESHOLD, and on Move 2 (move_count == 2 < LMP limit 4,
        // 540 + 240 > 600 so FP does not fire), multi-threat closure closes the remaining quiets.
        let pos = Board::from_fen("7k/8/8/8/1p4p1/2N2N2/P7/6K1 w - - 0 1").unwrap();
        assert!(has_multiple_lesser_threats(&pos));

        let tt_on = TranspositionTable::new(1);
        let mut hist_on = HistoryTables::default();
        let mut td_on = ThreadData::new(&pos, Some(&tt_on), Some(&mut hist_on));
        let _ =
            search_node::<{ CFG_ALL_SELECTIVE & !(CFG_RAZOR | CFG_LQC) }, false>(&mut td_on, 600, 601, 1, false, 1, 0);

        let tt_off = TranspositionTable::new(1);
        let mut hist_off = HistoryTables::default();
        let mut td_off = ThreadData::new(&pos, Some(&tt_off), Some(&mut hist_off));
        let _ = search_node::<{ CFG_ALL_SELECTIVE & !(CFG_RAZOR | CFG_LQC | CFG_MULTI_THREAT_CLOSURE) }, false>(
            &mut td_off,
            600,
            601,
            1,
            false,
            1,
            0,
        );
        assert!(td_on.nodes < td_off.nodes, "expected multi-threat closure {} < {}", td_on.nodes, td_off.nodes);
    }

    #[test]
    fn low_depth_singular_extension_extends_first_move_on_cut_nodes_below_alpha() {
        // White has a single legal move (1. Ka1-b1), so Move 1 is deterministic.
        let pos = Board::from_fen("7k/8/8/8/8/2p5/p1p5/K7 w - - 0 1").unwrap();
        let first_mv = pos.generate_all_moves()[0];
        let mut child = pos.clone();
        child.make_move(first_mv);

        // At depth = 5 (!PV, cut_node = true, static_eval = -300 <= alpha - 25 with alpha = 100),
        // LDSE extends Move 1 from base_child_depth = 4 to child_depth = 5.
        let tt_on = TranspositionTable::new(1);
        let mut hist_on = HistoryTables::default();
        let mut td_on = ThreadData::new(&pos, Some(&tt_on), Some(&mut hist_on));
        let _ =
            search_node::<{ CFG_ALL_SELECTIVE & !(CFG_IIR | CFG_RAZOR) }, false>(&mut td_on, 100, 101, 5, true, 1, 0);
        let e_on = tt_on.read(child.hash(), 0, 2).unwrap();

        let tt_off = TranspositionTable::new(1);
        let mut hist_off = HistoryTables::default();
        let mut td_off = ThreadData::new(&pos, Some(&tt_off), Some(&mut hist_off));
        let _ = search_node::<{ CFG_ALL_SELECTIVE & !(CFG_IIR | CFG_RAZOR | CFG_LDSE) }, false>(
            &mut td_off,
            100,
            101,
            5,
            true,
            1,
            0,
        );
        let e_off = tt_off.read(child.hash(), 0, 2).unwrap();

        assert_eq!(e_on.depth, e_off.depth + 1);
    }
}
