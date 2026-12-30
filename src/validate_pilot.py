"""Read-only validation of reviewed pilot data; standard library only."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any


JSONL_FILES = ("histories", "states", "questions", "annotations")
PHASES = ("before", "after")


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def parse_json(text: str) -> Any:
    return json.loads(text, object_pairs_hook=_unique_keys)


def load_bundle(directory: Path) -> dict[str, Any]:
    bundle: dict[str, Any] = {}
    for name in JSONL_FILES:
        rows = []
        for line_number, line in enumerate(
            (directory / f"{name}.jsonl").read_text(encoding="utf-8-sig").splitlines(), 1
        ):
            if not line.strip():
                raise ValueError(f"{name}.jsonl:{line_number}: empty JSONL row")
            try:
                rows.append(parse_json(line))
            except ValueError as exc:
                raise ValueError(f"{name}.jsonl:{line_number}: {exc}") from exc
        bundle[name] = rows
    return bundle


def validate_bundle(bundle: dict[str, Any]) -> list[str]:
    """Check structure and consistency, without deciding semantic sufficiency."""
    errors: list[str] = []

    def check(condition: bool, message: str) -> None:
        if not condition:
            errors.append(message)

    def rows(value: Any, where: str) -> list[dict[str, Any]]:
        if not isinstance(value, list) or not all(isinstance(row, dict) for row in value):
            errors.append(f"{where}: expected a list of objects")
            return []
        return value

    def ids(value: Any, where: str) -> list[str]:
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            errors.append(f"{where}: expected a list of IDs")
            return []
        check(len(value) == len(set(value)), f"{where}: duplicate IDs")
        return value

    def index(records: list[dict[str, Any]], field: str, where: str) -> dict[str, Any]:
        result = {}
        for row in records:
            key = row.get(field)
            if not isinstance(key, str) or not key:
                errors.append(f"{where}: missing {field}")
                continue
            check(key not in result, f"{where}: duplicate {field} {key}")
            result[key] = row
        return result

    histories = index(rows(bundle.get("histories"), "histories"), "history_id", "histories")
    states = index(rows(bundle.get("states"), "states"), "state_id", "states")
    questions = index(rows(bundle.get("questions"), "questions"), "question_id", "questions")
    annotations = index(rows(bundle.get("annotations"), "annotations"), "history_id", "annotations")
    check(bool(histories), "histories: empty dataset")
    check(set(annotations) == set(histories), "annotations: history coverage mismatch")
    check({q.get("type") for q in questions.values()} == {
        "affected_preference", "unaffected_preference", "new_choice"
    } and len(questions) == 3, "questions: expected three distinct question types")

    message_maps: dict[str, dict[str, Any]] = {}
    positions: dict[str, dict[str, int]] = {}
    user_splits: dict[str, set[str]] = {}
    pairs: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for hid, history in histories.items():
        check(hid == f"{history.get('template_id')}_{history.get('variant')}", f"{hid}: history ID mismatch")
        check("review_status" not in history, f"{hid}: review status belongs only in annotations")
        check(history.get("language") == "en", f"{hid}: expected English experimental text")
        split = history.get("split")
        check(split in {"train", "validation", "test"}, f"{hid}: invalid split")
        if history.get("template_id") in ("001", "002", "003", "004"):
            check(split == "train", f"{hid}: development example outside train")
        uid = history.get("user_id")
        check(isinstance(uid, str) and bool(uid), f"{hid}: missing user ID")
        user_splits.setdefault(str(uid), set()).add(str(split))
        pairs.setdefault((str(history.get("template_id")), str(uid)), []).append(history)
        sessions = rows(history.get("sessions"), f"{hid}.sessions")
        check(4 <= len(sessions) <= 8, f"{hid}: expected 4-8 sessions for this pilot")
        index(sessions, "session_id", f"{hid}.sessions")
        flat = []
        times = []
        for session in sessions:
            try:
                times.append(datetime.fromisoformat(session["started_at"]))
            except (ValueError, KeyError, TypeError):
                errors.append(f"{hid}: invalid session timestamp")
            messages = rows(session.get("messages"), f"{hid}.messages")
            check([m.get("role") for m in messages] == ["user", "assistant"],
                  f"{hid}: this format requires user/assistant session pairs")
            for message in messages:
                check(isinstance(message.get("content"), str) and bool(message["content"]),
                      f"{hid}: missing message content")
            flat.extend(messages)
        try:
            check(times == sorted(times), f"{hid}: sessions out of chronological order")
        except TypeError:
            errors.append(f"{hid}: mixed timestamp timezone conventions")
        message_maps[hid] = index(flat, "message_id", f"{hid}.messages")
        positions[hid] = {mid: position for position, mid in enumerate(message_maps[hid])}
    for uid, splits in user_splits.items():
        check(len(splits) == 1, f"{uid}: user crosses splits")
    for key, pair in pairs.items():
        check(len(pair) == 2 and {h.get("variant") for h in pair} == {"A", "B"},
              f"{key}: expected one A/B pair")
        check(len({len(h.get("sessions", [])) for h in pair}) == 1, f"{key}: session counts differ")
        check(len({h.get("split") for h in pair}) == 1, f"{key}: template crosses splits")

    state_phases = {hid: [] for hid in histories}
    for sid, state in states.items():
        hid = state.get("history_id")
        check(hid in histories, f"{sid}: unknown history")
        if hid not in histories:
            continue
        phase = state.get("phase")
        check(phase in PHASES, f"{sid}: invalid phase")
        check(sid == f"{hid}_{phase}", f"{sid}: state ID mismatch")
        state_phases[hid].append(phase)
        check(state.get("cutoff_message_id") in message_maps[hid], f"{sid}: unknown cutoff")
        check(set(ids(state.get("question_ids"), f"{sid}.question_ids")) == set(questions),
              f"{sid}: question coverage mismatch")
    for hid, phases in state_phases.items():
        check(sorted(str(p) for p in phases) == sorted(PHASES), f"{hid}: expected before/after states")

    def source_span(source: Any, hid: str, where: str) -> None:
        if not isinstance(source, dict):
            errors.append(f"{where}: missing source span")
            return
        mid = source.get("message_id")
        message = message_maps[hid].get(mid)
        if message is None:
            errors.append(f"{where}: unknown source message")
            return
        check(message.get("role") == "user", f"{where}: source must be a user message")
        text = message.get("content", "")
        start, end, quote = source.get("start_char"), source.get("end_char"), source.get("quote")
        valid = type(start) is int and type(end) is int and 0 <= start < end <= len(text)
        check(valid and isinstance(quote, str) and text[start:end] == quote,
              f"{where}: quote/offset mismatch")

    for hid, annotation in annotations.items():
        if hid not in histories:
            continue
        permitted = {"history_id", "review_status", "episode_groups",
                     "facts_with_quotes", "correction_scope", "gold_states"}
        check(set(annotation) == permitted, f"{hid}: unexpected or missing annotation fields")
        status = annotation.get("review_status")
        check(status in ("pending", "reviewed"), f"{hid}: invalid review status")
        if status == "pending":
            errors.append(f"{hid}: still pending")
            if all(annotation.get(key) is None for key in (
                "episode_groups", "facts_with_quotes", "correction_scope", "gold_states"
            )):
                continue
        groups = index(rows(annotation.get("episode_groups"), f"{hid}.episodes"), "episode_id", f"{hid}.episodes")
        facts = index(rows(annotation.get("facts_with_quotes"), f"{hid}.facts"), "fact_id", f"{hid}.facts")
        grouped_messages: list[str] = []
        for eid, group in groups.items():
            mids = ids(group.get("message_ids"), f"{hid}.{eid}.messages")
            check(bool(mids) and set(mids) <= set(message_maps[hid]), f"{hid}.{eid}: unknown/empty messages")
            grouped_messages.extend(mids)
            check(isinstance(group.get("subject"), dict) and set(group["subject"]) == set(PHASES),
                  f"{hid}.{eid}: missing phase subjects")
        check(len(grouped_messages) == len(set(grouped_messages)), f"{hid}: message assigned to multiple episodes")
        for fid, fact in facts.items():
            source_span(fact.get("source"), hid, f"{hid}.{fid}")
            eid = fact.get("episode_id")
            check(isinstance(fact.get("subject"), dict) and set(fact["subject"]) == set(PHASES),
                  f"{hid}.{fid}: missing phase subjects")
            check(isinstance(fact.get("relation"), dict) and set(fact["relation"]) == set(PHASES),
                  f"{hid}.{fid}: missing phase relations")
            if eid is not None:
                check(eid in groups, f"{hid}.{fid}: unknown episode")
                if eid in groups:
                    check(fact.get("source", {}).get("message_id") in groups[eid].get("message_ids", []),
                          f"{hid}.{fid}: source outside episode")
                    check(fact.get("subject") == groups[eid].get("subject"), f"{hid}.{fid}: episode subject mismatch")

        correction = annotation.get("correction_scope")
        if not isinstance(correction, dict):
            errors.append(f"{hid}: missing correction")
            continue
        source_span(correction.get("source"), hid, f"{hid}.correction")
        check(correction.get("type") == "episode_subject_change" and correction.get("effective_phase") == "after",
              f"{hid}: unsupported correction type/phase in this pilot format")
        targets = ids(correction.get("target_episode_ids"), f"{hid}.correction.episodes")
        check(bool(targets) and set(targets) <= set(groups), f"{hid}: unknown/empty correction episodes")
        target_facts = ids(correction.get("target_fact_ids"), f"{hid}.correction.facts")
        expected_targets = {fid for fid, f in facts.items() if f.get("episode_id") in targets}
        check(set(target_facts) == expected_targets, f"{hid}: correction fact scope mismatch")
        check(set(ids(correction.get("unaffected_fact_ids"), f"{hid}.correction.unaffected")) == set(facts) - expected_targets,
              f"{hid}: unaffected fact coverage mismatch")
        for eid, group in groups.items():
            subjects = group.get("subject", {})
            if not isinstance(subjects, dict):
                continue
            if eid in targets:
                check(subjects.get("before") == correction.get("old_value") and subjects.get("after") == correction.get("new_value"),
                      f"{hid}.{eid}: correction old/new subject mismatch")
            else:
                check(subjects.get("before") == subjects.get("after"), f"{hid}.{eid}: unrelated subject changed")
        for fid in set(facts) - expected_targets:
            check(facts[fid].get("subject", {}).get("before") == facts[fid].get("subject", {}).get("after"),
                  f"{hid}.{fid}: unaffected subject changed")

        gold = index(rows(annotation.get("gold_states"), f"{hid}.gold_states"), "state_id", f"{hid}.gold_states")
        check(set(gold) == {sid for sid, s in states.items() if s.get("history_id") == hid}, f"{hid}: gold state coverage mismatch")
        for sid, snapshot in gold.items():
            if sid not in states or states[sid].get("history_id") != hid:
                errors.append(f"{hid}.{sid}: unknown gold state")
                continue
            state = states[sid]
            phase = state.get("phase")
            cutoff = positions[hid].get(state.get("cutoff_message_id"), -1)
            check(snapshot.get("phase") == phase, f"{sid}: gold phase mismatch")
            correction_pos = positions[hid].get(correction.get("source", {}).get("message_id"), -1)
            check((phase == "before" and cutoff < correction_pos) or (phase == "after" and cutoff >= correction_pos >= 0),
                  f"{sid}: correction visibility mismatch")
            answers = snapshot.get("answers")
            if not isinstance(answers, dict):
                errors.append(f"{sid}: missing answers")
                continue
            check(set(answers) == set(questions), f"{sid}: gold question coverage mismatch")
            for qid, answer in answers.items():
                if qid not in questions or not isinstance(answer, dict):
                    errors.append(f"{sid}.{qid}: malformed answer")
                    continue
                question = questions[qid]
                where = f"{sid}.{qid}"
                choice = question.get("type") == "new_choice"
                value = answer.get("action" if choice else "status")
                allowed = question.get("allowed_actions" if choice else "allowed_statuses", [])
                check(value in allowed, f"{where}: invalid answer value")
                fids = ids(answer.get("supporting_fact_ids"), f"{where}.facts")
                check(set(fids) <= set(facts), f"{where}: unknown supporting fact")
                mids = ids(answer.get("context_message_ids"), f"{where}.context")
                sources = [facts[fid].get("source", {}).get("message_id") for fid in fids if fid in facts]
                for mid in mids + sources:
                    check(mid in positions[hid] and positions[hid][mid] <= cutoff, f"{where}: future/unknown citation {mid}")
                if choice:
                    if value == "ASK":
                        check(bool(answer.get("clarification_question_en")), f"{where}: ASK needs clarification")
                    else:
                        check(bool(fids), f"{where}: personalized choice lacks evidence")
                        for fid in fids:
                            fact = facts.get(fid, {})
                            check(fact.get("subject", {}).get(phase) == "user",
                                  f"{where}: choice based on another subject")
                            check(fact.get("preference_id") == answer.get("related_preference_id"),
                                  f"{where}: unrelated choice evidence")
                    continue
                support_sets = answer.get("alternative_support_sets")
                if not isinstance(support_sets, list):
                    errors.append(f"{where}: missing alternative support sets")
                    support_sets = []
                for support_set in support_sets:
                    members = ids(support_set, f"{where}.support_set")
                    check(bool(members) and set(members) <= set(fids), f"{where}: invalid support set")
                expected_eids = {facts[fid].get("episode_id") for fid in fids if fid in facts} - {None}
                check(set(ids(answer.get("independent_episode_ids"), f"{where}.episodes")) == expected_eids,
                      f"{where}: independent episode accounting mismatch")
                if value in {"SUPPORTED", "REFUTED"}:
                    check(bool(fids) and bool(support_sets), f"{where}: decision lacks justification")
                    expected_relation = "supports" if value == "SUPPORTED" else "refutes"
                    for fid in fids:
                        if fid not in facts:
                            continue
                        fact = facts[fid]
                        check(fact.get("subject", {}).get(phase) == "user", f"{where}: evidence about another subject")
                        check(fact.get("preference_id") == answer.get("preference_id"), f"{where}: wrong preference evidence")
                        check(fact.get("relation", {}).get(phase) == expected_relation, f"{where}: evidence relation mismatch")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path,
                        default=Path(__file__).resolve().parents[1] / "data" / "pilot_001")
    args = parser.parse_args()
    try:
        bundle = load_bundle(args.directory)
        errors = validate_bundle(bundle)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        print(f"ERROR: malformed or unreadable data: {exc}")
        return 1
    if errors:
        for error in errors:
            label = "PENDING" if error.endswith(": still pending") else "ERROR"
            print(f"{label}: {error}")
        return 1
    answers = sum(len(s["answers"]) for a in bundle["annotations"] for s in a["gold_states"])
    print(f"OK: {len(bundle['histories'])} histories, {len(bundle['states'])} states, {answers} reviewed answers.")
    print("Structural checks only; semantic accuracy and H1 are not measured.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
