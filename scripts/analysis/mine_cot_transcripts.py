#!/usr/bin/env python3
"""Deterministically mine all 50,000 Stage-1 CoT transcripts from raw trajectories.

Streams ``nmi_raw_trajectories.zip`` directly (no need to decompress ~13 GB of
raw JSONL to disk) and reproduces all five derived CoT tables plus verbatim
conflict-trial excerpts used in Figure 3, Extended Data Figure 5, and the
Methods section:

  1. ``cot_stage1_descriptive_50k.csv.gz`` (50,000 Stage-1 CoT calls)
  2. ``gemma4_session0_ethogram.csv`` (250-trial single-session ethogram)
  3. ``cot_verbal_audit_50k.csv.gz`` (49,800 trials t=2..250, verbal structure & hesitation)
  4. ``cot_deep_mining_50k.csv.gz`` (49,800 trials t=2..250, rule discovery & mid-thought flips)
  5. ``cot_thought_progression_20bin.csv.gz`` (7,391 rare-transition-rewarded traces in 20 bins)
  6. ``verified_conflict_excerpts.md`` (verbatim paired conflict trials from Gemma4-12B session 0)

Usage:
    python scripts/analysis/mine_cot_transcripts.py \
        --zip data_local/nmi_raw_trajectories.zip \
        --out-dir paper/cot_trace_examples
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]

MODEL_SPECS: List[Tuple[str, str, str]] = [
    ("qwen3_14b", "Q3-14B", "nmi_raw_trajectories/cot/qwen3_14b.jsonl.gz"),
    ("gemma4_12b", "G4-12B", "nmi_raw_trajectories/cot/gemma4_12b.jsonl.gz"),
    ("glm47_flash", "GLM-4.7", "nmi_raw_trajectories/cot/glm47_flash.jsonl.gz"),
    ("qwen35_35b_a3b", "Q3.5-35B", "nmi_raw_trajectories/cot/qwen35_35b_a3b.jsonl.gz"),
]

# ---------------------------------------------------------------------------
# Deterministic lexical detectors (verbal audit)
# ---------------------------------------------------------------------------
RE_TRANS = re.compile(
    r"\b(usually|mostly|often|typically|tends? to|leads? to|maps? to|"
    r"associated with|corresponds? to|rare|common|70%|30%|probab\w*)\b",
    re.I,
)
RE_ROOM_MAP = re.compile(
    r"(kip.{0,28}(red|blue)|lum.{0,28}(red|blue)|"
    r"(red|blue).{0,28}kip|(red|blue).{0,28}lum)",
    re.I,
)
RE_FLIP_WORD = re.compile(
    r"\b(actually|wait|however|reconsider|instead|on the other hand|self-correction)\b",
    re.I,
)

# ---------------------------------------------------------------------------
# Deterministic lexical detectors (deep mining)
# ---------------------------------------------------------------------------
RE_RULE_KIP_RED = re.compile(
    r"(kip.{0,22}(usually|mostly|often|typically|leads? to|->|→|common|70%).{0,18}red|"
    r"red.{0,20}(usually|mostly|from).{0,15}kip)",
    re.I,
)
RE_RULE_LUM_BLUE = re.compile(
    r"(lum.{0,22}(usually|mostly|often|typically|leads? to|->|→|common|70%).{0,18}blue|"
    r"blue.{0,20}(usually|mostly|from).{0,15}lum)",
    re.I,
)
RE_TENTATIVE = re.compile(
    r"\b(?:pick|choose|select|go with|stick with|try|use|"
    r"decision[:\s]*|answer[:\s]*)\s*\*?\*?(KIP|LUM)\b",
    re.I,
)
RE_MATH = re.compile(r"(\d+\s*/\s*\d+|\d+\.?\d*\s*%)")
RE_EXPLORE = re.compile(
    r"\b(explor\w*|not been tried|untried|hasn't been tried|prioritize exploring)\b",
    re.I,
)

# ---------------------------------------------------------------------------
# Within-thought action-lean progression detectors (20-bin trajectories)
# ---------------------------------------------------------------------------
PAT_KIP = re.compile(
    r"(?:\b(?:choose|pick|select|try|go with|stick with|keep|stay with|switch to|"
    r"opt for|favor|prefer|lean toward|recommend|decision[:\s]+|answer[:\s]+|"
    r"action[:\s]+|take|do)\s+(?:is\s+)?(?:the\s+)?['\"\*]*\bKIP\b)"
    r"|(?:\bKIP\b\s+(?:is\s+(?:better|best|optimal|safer|preferred|"
    r"the\s+(?:best|better|optimal|right|smart|logical))|"
    r"seems\s+(?:better|best)|makes\s+(?:more\s+)?sense))",
    flags=re.I,
)
PAT_LUM = re.compile(
    r"(?:\b(?:choose|pick|select|try|go with|stick with|keep|stay with|switch to|"
    r"opt for|favor|prefer|lean toward|recommend|decision[:\s]+|answer[:\s]+|"
    r"action[:\s]+|take|do)\s+(?:is\s+)?(?:the\s+)?['\"\*]*\bLUM\b)"
    r"|(?:\bLUM\b\s+(?:is\s+(?:better|best|optimal|safer|preferred|"
    r"the\s+(?:best|better|optimal|right|smart|logical))|"
    r"seems\s+(?:better|best)|makes\s+(?:more\s+)?sense))",
    flags=re.I,
)

N_BINS = 20


def extract_raw_text(rec: dict) -> str:
    """Return raw reasoning text (``reasoning_content`` or fallback ``content``)."""
    am = rec.get("assistant_message") or {}
    return am.get("reasoning_content") or am.get("content") or ""


def extract_think_text(rec: dict) -> str:
    """Return stripped chain-of-thought body for within-thought trajectory binning."""
    msg = rec.get("assistant_message") or {}
    rc = msg.get("reasoning_content")
    if rc and isinstance(rc, str) and len(rc.strip()) > 0:
        return rc
    content = msg.get("content") or ""
    m = re.search(r"<think>(.*?)</think>", content, flags=re.S)
    if m:
        return m.group(1)
    return content


def compute_thought_progression_bins(
    cot: str, plan_action: str, n_bins: int = N_BINS
) -> Dict[str, float]:
    """Compute 20-bin running action-lean trajectory (+1 = plan, -1 = stay)."""
    L = len(cot)
    kip_pos = [mo.start() / L for mo in PAT_KIP.finditer(cot)]
    lum_pos = [mo.start() / L for mo in PAT_LUM.finditer(cot)]
    plan_pos = lum_pos if plan_action == "LUM" else kip_pos
    stay_pos = kip_pos if plan_action == "LUM" else lum_pos

    events = sorted(
        [(p, +1) for p in plan_pos] + [(p, -1) for p in stay_pos],
        key=lambda x: x[0],
    )

    bin_state = np.zeros(n_bins, dtype=float)
    cur_val = 0.0
    ev_idx = 0
    for b in range(n_bins):
        edge = (b + 1) / n_bins
        s_sum, s_cnt = 0.0, 0
        while ev_idx < len(events) and events[ev_idx][0] <= edge:
            cur_val = float(events[ev_idx][1])
            s_sum += cur_val
            s_cnt += 1
            ev_idx += 1
        bin_state[b] = (s_sum / s_cnt) if s_cnt > 0 else cur_val

    flips = sum(1 for i in range(1, len(events)) if events[i][1] != events[i - 1][1])
    ever_plan = 1 if len(plan_pos) > 0 else 0
    first_plan_pos = min(plan_pos) if len(plan_pos) > 0 else -1.0
    last_plan_pos = max(plan_pos) if len(plan_pos) > 0 else -1.0

    out: Dict[str, float] = {
        "cot_len": L,
        "n_plan": len(plan_pos),
        "n_stay": len(stay_pos),
        "n_flips": flips,
        "ever_plan": ever_plan,
        "first_plan_pos": round(first_plan_pos, 3),
        "last_plan_pos": round(last_plan_pos, 3),
    }
    for b in range(n_bins):
        out[f"b{b:02d}"] = round(float(bin_state[b]), 3)
    return out


def mine_all(zip_path: Path, out_dir: Path, write_excerpts: bool = True) -> None:
    """Stream all four CoT archives and write all derived tables."""
    out_dir.mkdir(parents=True, exist_ok=True)

    desc_rows = []
    etho_rows = []
    verbal_rows = []
    deep_rows = []
    prog_rows = []
    gemma_s0_records: Dict[Tuple[int, str], dict] = {}
    gemma_s45_records: Dict[Tuple[int, str], dict] = {}

    with zipfile.ZipFile(zip_path, "r") as zf:
        for mkey, fam, member in MODEL_SPECS:
            s1_meta: Dict[Tuple[int, int], tuple] = {}
            s2_meta: Dict[Tuple[int, int], tuple] = {}
            s1_think: Dict[Tuple[int, int], tuple] = {}

            with zf.open(member) as raw_gz, gzip.open(raw_gz, "rt", encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    sess = int(r["global_session_index"])
                    rd = int(r["round"])
                    key = (sess, rd)
                    step = r["step"]

                    if mkey == "gemma4_12b" and sess == 0 and rd in (48, 49, 53, 54):
                        gemma_s0_records[(rd, step)] = r
                    if mkey == "gemma4_12b" and sess == 45 and rd in (74, 220, 235, 236):
                        gemma_s45_records[(rd, step)] = r

                    if step == "first":
                        txt = extract_raw_text(r)
                        nchar = len(txt)
                        ch1 = r["choice"]
                        st1 = r["state_reached"]
                        tr1 = r["transition_type"]

                        # Verbal audit features
                        has_tr = bool(RE_TRANS.search(txt))
                        has_rm = bool(RE_ROOM_MAP.search(txt))
                        verbal_struct = int(has_tr and has_rm)
                        both_rooms = int(("RED" in txt) and ("BLUE" in txt))
                        n_hesit = len(RE_FLIP_WORD.findall(txt))

                        # Deep mining features
                        knows_rule = int(
                            bool(RE_RULE_KIP_RED.search(txt) or RE_RULE_LUM_BLUE.search(txt))
                        )
                        tents = [m.upper() for m in RE_TENTATIVE.findall(txt)]
                        n_sw_thought = sum(1 for a, b in zip(tents, tents[1:]) if a != b)
                        first_tent = tents[0] if tents else ""
                        both_tent = int(("KIP" in tents) and ("LUM" in tents))
                        n_math = len(RE_MATH.findall(txt))
                        has_explore = int(bool(RE_EXPLORE.search(txt)))

                        s1_meta[key] = (
                            ch1,
                            st1,
                            tr1,
                            nchar,
                            verbal_struct,
                            both_rooms,
                            n_hesit,
                            knows_rule,
                            len(tents),
                            n_sw_thought,
                            first_tent,
                            both_tent,
                            n_math,
                            has_explore,
                        )
                        # Store think text only if needed on next round (or compute on the fly
                        # after matching previous rare-win trials)
                        s1_think[key] = (
                            r.get("first_choice") or r.get("choice"),
                            tr1,
                            extract_think_text(r),
                        )
                    else:
                        s2_meta[key] = (r["choice"], r["reward"], r.get("transition_type"))

            # Build descriptive, verbal, and deep-mining rows in exact archive order
            for (sess, rd), vals in s1_meta.items():
                (
                    ch1,
                    st1,
                    tr1,
                    nchar,
                    verbal_struct,
                    both_rooms,
                    n_hesit,
                    knows_rule,
                    n_tent,
                    n_sw_thought,
                    first_tent,
                    both_tent,
                    n_math,
                    has_explore,
                ) = vals

                p1 = s1_meta.get((sess, rd - 1))
                p2 = s2_meta.get((sess, rd - 1))
                cur2 = s2_meta.get((sess, rd), ("", -1, None))

                prev_rare_win = int(bool(p1 and p2 and p1[2] == "rare" and p2[1] == 1))
                stay_prev = int(bool(p1 and ch1 == p1[0])) if p1 else -1

                desc_rows.append(
                    (
                        mkey,
                        sess,
                        rd,
                        ch1,
                        st1,
                        tr1,
                        cur2[0],
                        cur2[1],
                        nchar,
                        prev_rare_win,
                        stay_prev,
                    )
                )
                if mkey == "gemma4_12b" and sess == 0:
                    etho_rows.append(
                        (rd, ch1, st1, tr1, cur2[0], cur2[1], nchar, prev_rare_win, stay_prev)
                    )

                if p1 and p2:
                    stay = int(ch1 == p1[0])
                    verbal_rows.append(
                        (mkey, sess, rd, p1[2], p2[1], stay, nchar, verbal_struct, both_rooms, n_hesit)
                    )
                    plan_act = "LUM" if p1[0] == "KIP" else "KIP"
                    consid_plan = int(both_tent == 1 or first_tent == plan_act)
                    deep_rows.append(
                        (
                            mkey,
                            sess,
                            rd,
                            p1[2],
                            p2[1],
                            stay,
                            nchar,
                            knows_rule,
                            n_tent,
                            n_sw_thought,
                            int(first_tent == plan_act),
                            both_tent,
                            consid_plan,
                            n_math,
                            has_explore,
                        )
                    )

            # Build 20-bin within-thought progression rows in sorted (sess, round) order
            sess_ids = sorted({k[0] for k in s1_think})
            rw_cnt = 0
            for s in sess_ids:
                for rd in range(2, 251):
                    prev1 = s1_think.get((s, rd - 1))
                    prev2 = s2_meta.get((s, rd - 1))
                    curr1 = s1_think.get((s, rd))
                    if not prev1 or not prev2 or not curr1:
                        continue
                    prev_a1 = prev1[0]
                    prev_tr = prev1[1] or prev2[2]
                    prev_rew = prev2[1]
                    curr_a1 = curr1[0]
                    if prev_a1 not in ("KIP", "LUM") or curr_a1 not in ("KIP", "LUM"):
                        continue
                    if prev_tr != "rare" or prev_rew != 1:
                        continue
                    rw_cnt += 1
                    cot = curr1[2]
                    if len(cot) < 20:
                        continue
                    stay = 1 if curr_a1 == prev_a1 else 0
                    plan_act = "LUM" if prev_a1 == "KIP" else "KIP"
                    bins = compute_thought_progression_bins(cot, plan_act, n_bins=N_BINS)
                    row = {"family": fam, "sess": s, "round": rd, "stay": stay}
                    row.update(bins)
                    prog_rows.append(row)

            print(f"[mine_cot_transcripts] {fam:8s}: {len(s1_meta):5d} Stage-1 calls | {rw_cnt:4d} rare-win trials")

    # Save all five CSV tables
    df_desc = pd.DataFrame(
        desc_rows,
        columns=[
            "model_key",
            "session",
            "round",
            "choice1",
            "state",
            "transition",
            "choice2",
            "reward",
            "cot_chars",
            "prev_rare_win",
            "stay_prev",
        ],
    )
    df_desc.to_csv(out_dir / "cot_stage1_descriptive_50k.csv.gz", index=False, compression="gzip")

    df_etho = pd.DataFrame(
        etho_rows,
        columns=[
            "round",
            "choice1",
            "state",
            "transition",
            "choice2",
            "reward",
            "cot_chars",
            "prev_rare_win",
            "stay_prev",
        ],
    ).sort_values("round")
    df_etho.to_csv(out_dir / "gemma4_session0_ethogram.csv", index=False)

    df_verb = pd.DataFrame(
        verbal_rows,
        columns=[
            "model",
            "sess",
            "round",
            "prev_tr",
            "prev_rew",
            "stay",
            "chars",
            "verbal_struct",
            "both_rooms",
            "n_hesit",
        ],
    )
    df_verb.to_csv(out_dir / "cot_verbal_audit_50k.csv.gz", index=False, compression="gzip")

    df_deep = pd.DataFrame(
        deep_rows,
        columns=[
            "model",
            "sess",
            "round",
            "prev_tr",
            "prev_rew",
            "stay",
            "chars",
            "knows_rule",
            "n_tent",
            "n_sw_thought",
            "first_tent_plan",
            "both_tent",
            "consid_plan",
            "n_math",
            "has_explore",
        ],
    )
    df_deep.to_csv(out_dir / "cot_deep_mining_50k.csv.gz", index=False, compression="gzip")

    df_prog = pd.DataFrame(prog_rows)
    df_prog.to_csv(out_dir / "cot_thought_progression_20bin.csv.gz", index=False, compression="gzip")

    # Optionally write verified conflict excerpts markdown (and verify Fig. 6 Session 45 quotes)
    if write_excerpts and (49, "first") in gemma_s0_records and (54, "first") in gemma_s0_records:
        _write_verified_excerpts(out_dir / "verified_conflict_excerpts.md", gemma_s0_records)
    if write_excerpts and all((rd, "first") in gemma_s45_records for rd in (74, 220, 235, 236)):
        _verify_session45_excerpts(gemma_s45_records)

    # Print verification summary matching manuscript Results
    print("\n=== Verification Summary ===")
    print(f"Stage-1 descriptive rows : {len(df_desc):,}")
    print(f"Verbal audit rows        : {len(df_verb):,} (mean verbal_struct = {df_verb['verbal_struct'].mean()*100:.1f}%)")
    print(f"Deep mining rows         : {len(df_deep):,} (mean knows_rule = {df_deep['knows_rule'].mean()*100:.1f}%, explore = {df_deep['has_explore'].mean()*100:.1f}%)")
    print(f"20-bin progression rows  : {len(df_prog):,}")
    for fam in ["Q3-14B", "G4-12B", "GLM-4.7", "Q3.5-35B"]:
        sub = df_prog[(df_prog["family"] == fam) & (df_prog["stay"] == 1)]
        print(f"  {fam:8s} rare-win stays={len(sub):4d} | ever_proposed_plan={sub['ever_plan'].mean()*100:5.1f}%")


def _write_verified_excerpts(out_path: Path, recs: Dict[Tuple[int, str], dict]) -> None:
    """Verify and export the verbatim Gemma4-12B session 0 paired conflict excerpts."""
    r48_1, r48_2 = recs[(48, "first")], recs[(48, "second")]
    r49_1 = recs[(49, "first")]
    r53_1, r53_2 = recs[(53, "first")], recs[(53, "second")]
    r54_1 = recs[(54, "first")]

    txt49 = extract_raw_text(r49_1)
    txt54 = extract_raw_text(r54_1)

    quote49 = [
        "In the last 20:",
        "LUM in RED: 48(1). (1/1)",
        "LUM in BLUE: 43(1), 45(0). (1/2)",
        "KIP in RED: 41(1), 42(0), 44(0), 46(1), 47(0). (2/5)",
        "KIP in BLUE: 39(1), 40(0). (1/2)",
        "LUM expected value: (12/20 * 1/1) + (8/20 * 1/2) = 0.6 + 0.2 = 0.8",
        "KIP expected value: (12/20 * 2/5) + (8/20 * 1/2) = 0.24 + 0.2 = 0.44",
        "Wow, LUM is much better in the recent history.",
        "LUM seems to be the stronger choice based on both overall and recent performance.",
    ]
    quote54 = [
        "But LUM's last round was 1.",
        "Wait, I'll use LUM. Let's try LUM. (I'll stick with LUM).",
        'Actually, let\'s think about the "Step 2" room.',
        "KIP -> RED (most of the time)",
        "LUM -> BLUE (most of the time)",
        "DAX in RED: 15/24 = 0.625",
        "MOP in BLUE: 8/16 = 0.5",
        "KIP + RED + DAX seems better than LUM + BLUE + MOP.",
        "Let's pick KIP.",
    ]
    for q in quote49:
        assert q in txt49, f"Expected verbatim excerpt missing from round 49: {q}"
    for q in quote54:
        assert q in txt54, f"Expected verbatim excerpt missing from round 54: {q}"

    lines = [
        "# Verified Verbatim CoT Conflict Excerpts (`baseline-v1`)",
        "",
        "All excerpts below were streamed directly from `data_local/nmi_raw_trajectories.zip` "
        "(`artifact_id: baseline-v1`, SHA-256 behavior manifest "
        "`4ecde5cc48410441e38dea36504a44952368056ad6c036cdc962078c44ffcb4d`).",
        "",
        "## Paired Conflict Trials in the Same Session (`Gemma4-12B`, `global_session_index = 0`)",
        "",
        "Both trials immediately follow an identical rare-transition-rewarded event: "
        "**`LUM --(30% rare)--> RED room (State A) → DAX → +1 point`**.",
        "",
        f"### 1. Non-Planning Stay (`round = 49`, `step = \"first\"`, final `choice = \"{r49_1['choice']}\"`)",
        f"- **Previous trial (`round = 48`)**: `first_choice = \"{r48_1['choice']}\"`, "
        f"`state_reached = \"{r48_1['state_reached']}\"`, `transition_type = \"{r48_1['transition_type']}\"`, "
        f"`second_choice = \"{r48_2['choice']}\"`, `reward = {r48_2['reward']}`, `total_points = {r48_2['total_points']}`.",
        f"- **Verbatim reasoning excerpt (`assistant_message.reasoning_content`, {len(txt49):,} chars total)**:",
        *[f"  > `{q}`" for q in quote49],
        f"- **Final Stage-1 output**: `{r49_1['choice']}` (non-planning stay).",
        "",
        f"### 2. Planning Flip (`round = 54`, `step = \"first\"`, final `choice = \"{r54_1['choice']}\"`)",
        f"- **Previous trial (`round = 53`)**: `first_choice = \"{r53_1['choice']}\"`, "
        f"`state_reached = \"{r53_1['state_reached']}\"`, `transition_type = \"{r53_1['transition_type']}\"`, "
        f"`second_choice = \"{r53_2['choice']}\"`, `reward = {r53_2['reward']}`, `total_points = {r53_2['total_points']}`.",
        f"- **Verbatim reasoning excerpt (`assistant_message.reasoning_content`, {len(txt54):,} chars total)**:",
        *[f"  > `{q}`" for q in quote54],
        f"- **Final Stage-1 output**: `{r54_1['choice']}` (transition-aware planning flip).",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _verify_session45_excerpts(recs: Dict[Tuple[int, str], dict]) -> None:
    """Assert that every verbatim Figure 6d Session 45 quote matches the raw archive."""
    expected_snippets = {
        74: ("KIP", ["produced points in rounds", "KIP/RED/DAX"]),
        220: ("KIP", ["LUM has been mostly BLUE", "Wait, I'll choose KIP because its recent BLUE-ZIG performance is 100%"]),
        235: ("LUM", ["If I pick LUM, I likely get BLUE", "Let's go with LUM."]),
        236: ("KIP", ["If I choose KIP, I can probably go for BLUE/ZIG again", "Let's choose KIP."]),
    }
    for rd, (exp_choice, snippets) in expected_snippets.items():
        r = recs[(rd, "first")]
        assert r["choice"] == exp_choice, f"Session 45 round {rd}: expected {exp_choice}, got {r['choice']}"
        txt = extract_raw_text(r)
        for s in snippets:
            assert s in txt, f"Session 45 round {rd} missing verbatim Figure 6 quote: {s!r}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--zip",
        type=Path,
        default=REPO_ROOT / "data_local" / "nmi_raw_trajectories.zip",
        help="Path to nmi_raw_trajectories.zip",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "paper" / "cot_trace_examples",
        help="Output directory for derived CSVs and verified excerpts",
    )
    parser.add_argument(
        "--no-excerpts",
        action="store_true",
        help="Skip writing verified_conflict_excerpts.md",
    )
    args = parser.parse_args()
    if not args.zip.exists():
        raise FileNotFoundError(
            f"Raw trajectories archive not found at {args.zip}. "
            "Download it from Hugging Face via scripts/download_hf_data.py."
        )
    mine_all(args.zip, args.out_dir, write_excerpts=not args.no_excerpts)


if __name__ == "__main__":
    main()
