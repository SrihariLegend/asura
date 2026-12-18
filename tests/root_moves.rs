use asura::{
    thread::IterationResult,
    types::{Score, mate_in, mated_in},
};

fn scored(score: i32) -> IterationResult {
    IterationResult { score, ..Default::default() }
}

#[test]
fn a_defence_found_later_replaces_a_move_believed_to_be_mated() {
    // Iteration d: every move looked mated; the best one was mated in 9 plies.
    let last = scored(mated_in(9));
    // Iteration d+1 finds a defence, a perpetual, a slower mate or a faster one:
    // none of them may restore the earlier move.
    for next in [-30, 0, mated_in(15), mated_in(3)] {
        assert!(!last.keeps_proven_win_over(&scored(next)), "rolled back to a mated move instead of {next}");
    }
}

#[test]
fn a_proven_win_survives_a_weaker_score() {
    let last = scored(mate_in(7));
    for next in [mate_in(11), 900, 0, mated_in(4)] {
        assert!(last.keeps_proven_win_over(&scored(next)), "a proven mate was replaced by {next}");
    }
}

#[test]
fn a_proven_win_survives_an_inexact_result() {
    let last = scored(mate_in(7));
    for (upperbound, lowerbound) in [(true, false), (false, true)] {
        let next = IterationResult {
            score: mate_in(5),
            upperbound,
            lowerbound,
            ..Default::default()
        };
        assert!(last.keeps_proven_win_over(&next), "a bound (upper {upperbound}, lower {lowerbound}) replaced a mate");
    }
}

#[test]
fn an_exact_equal_or_faster_win_replaces_a_proven_win() {
    let last = scored(mate_in(7));
    for next in [mate_in(7), mate_in(5), mate_in(1)] {
        assert!(!last.keeps_proven_win_over(&scored(next)), "kept mate_in(7) over {next}");
    }
}

#[test]
fn only_scores_at_or_beyond_the_mate_threshold_are_kept() {
    let next = scored(0);
    assert!(scored(Score::MATE_IN_MAX).keeps_proven_win_over(&next));
    assert!(!scored(Score::MATE_IN_MAX - 1).keeps_proven_win_over(&next));
    assert!(!IterationResult::default().keeps_proven_win_over(&next), "an unsearched result was kept");
}

#[test]
fn ordinary_scores_are_never_kept() {
    for last in [-500, -1, 0, 1, 500] {
        assert!(!scored(last).keeps_proven_win_over(&scored(-900)), "kept {last}");
    }
}
