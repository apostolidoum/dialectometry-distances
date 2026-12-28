import unicodedata
from collections import Counter
from pathlib import Path

RAW_DIR = Path("ud-treebanks-v2.19-samples")
ROM_DIR = Path("ud-treebanks-v2.19-samples-romanized")

# Older Python unicodedata omits names for some Plane 1/2/3 ideographic blocks
UNNAMED_RANGES = (
    (0x17000, 0x187FF, "TANGUT"),
    (0x18800, 0x18AFF, "TANGUT_COMPONENTS"),
    (0x18D00, 0x18D7F, "TANGUT_SUPP"),
    (0x20000, 0x323AF, "CJK_EXT"),
)


def script_of(ch: str) -> str:
    name = unicodedata.name(ch, "")
    if name:
        return name.split()[0]
    cp = ord(ch)
    for lo, hi, label in UNNAMED_RANGES:
        if lo <= cp <= hi:
            return label
    return f"UNNAMED_0x{cp >> 12:X}xxx"


def find_non_latin_letters(text: str) -> Counter:
    found: Counter = Counter()
    for ch in text:
        if ord(ch) < 128:
            continue
        if unicodedata.category(ch) not in ("Lu", "Ll", "Lt", "Lo"):
            continue
        if "LATIN" in unicodedata.name(ch, ""):
            continue
        found[script_of(ch)] += 1
    return found


def has_translit_misc(misc: str) -> bool:
    if misc == "_":
        return False
    return any(p.startswith(("LTranslit=", "Translit=")) for p in misc.split("|"))


def parse_conllu(path: Path) -> list[tuple[list[str], list[list[str]]]]:
    sents: list[tuple[list[str], list[list[str]]]] = []
    comments: list[str] = []
    tokens: list[list[str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            if comments or tokens:
                sents.append((comments, tokens))
                comments, tokens = [], []
        elif line.startswith("#"):
            comments.append(line)
        else:
            cols = line.split("\t")
            if len(cols) == 10:
                tokens.append(cols)
    if comments or tokens:
        sents.append((comments, tokens))
    return sents


def get_text_comment(comments: list[str]) -> str:
    for line in comments:
        if line.startswith("# text ="):
            return line[len("# text =") :].strip()
    return ""


def audit_pair(raw_path: Path, rom_path: Path) -> dict:
    raw_sents = parse_conllu(raw_path)
    rom_sents = parse_conllu(rom_path)

    info = {
        "sent_mismatch": (len(raw_sents), len(rom_sents))
        if len(raw_sents) != len(rom_sents)
        else None,
        "tok_mismatch": 0,
        "form_nl": 0,
        "lemma_nl": 0,
        "text_nl": 0,
        "collapsed_f": 0,
        "collapsed_l": 0,
        "new_qmark": 0,
        "new_fffd": 0,
        "new_space": 0,
        "source_masked": 0,
        "misc_translit": 0,
        "total_tokens": 0,
        "scripts": Counter(),
        "examples": [],
    }

    for s_idx, ((_, raw_toks), (rom_comments, rom_toks)) in enumerate(
        zip(raw_sents, rom_sents), 1
    ):
        if len(raw_toks) != len(rom_toks):
            info["tok_mismatch"] += 1
            continue

        text_nl = find_non_latin_letters(get_text_comment(rom_comments))
        if text_nl:
            info["text_nl"] += 1
            info["scripts"].update(text_nl)

        for rcols, mcols in zip(raw_toks, rom_toks):
            if not mcols[0].isdigit() or mcols[3] == "PUNCT":
                continue

            r_form, r_lemma = rcols[1], rcols[2]
            m_form, m_lemma, misc = mcols[1], mcols[2], mcols[9]
            info["total_tokens"] += 1

            if has_translit_misc(misc):
                info["misc_translit"] += 1

            if r_form.strip() == "_":
                info["source_masked"] += 1
            elif r_form.strip() and m_form.strip() in ("", "_"):
                info["collapsed_f"] += 1
                if len(info["examples"]) < 5:
                    info["examples"].append(
                        f"s{s_idx}:{mcols[0]} collapsed FORM {r_form!r}->{m_form!r}"
                    )

            if r_lemma.strip() not in ("", "_") and m_lemma.strip() in ("", "_"):
                info["collapsed_l"] += 1

            nl_f = find_non_latin_letters(m_form)
            nl_l = find_non_latin_letters(m_lemma)
            if nl_f:
                info["form_nl"] += 1
                info["scripts"].update(nl_f)
                if len(info["examples"]) < 5:
                    info["examples"].append(
                        f"s{s_idx}:{mcols[0]} non-Latin FORM {m_form!r}"
                    )
            if nl_l:
                info["lemma_nl"] += 1
                info["scripts"].update(nl_l)
                if len(info["examples"]) < 5 and not nl_f:
                    info["examples"].append(
                        f"s{s_idx}:{mcols[0]} non-Latin LEMMA {m_lemma!r}"
                    )

            if ("\ufffd" in m_form and "\ufffd" not in r_form) or (
                "\ufffd" in m_lemma and "\ufffd" not in r_lemma
            ):
                info["new_fffd"] += 1
                if len(info["examples"]) < 5:
                    info["examples"].append(
                        f"s{s_idx}:{mcols[0]} U+FFFD {m_form!r}/{m_lemma!r}"
                    )

            if ("?" in m_form and "?" not in r_form) or (
                "?" in m_lemma and "?" not in r_lemma
            ):
                info["new_qmark"] += 1
                if len(info["examples"]) < 5:
                    info["examples"].append(
                        f"s{s_idx}:{mcols[0]} new '?' {r_form!r}->{m_form!r}"
                    )

            if (" " in m_form.strip() and " " not in r_form.strip()) or (
                " " in m_lemma.strip() and " " not in r_lemma.strip()
            ):
                info["new_space"] += 1
                if len(info["examples"]) < 5:
                    info["examples"].append(
                        f"s{s_idx}:{mcols[0]} new space {r_form!r}->{m_form!r} / {r_lemma!r}->{m_lemma!r}"
                    )

    return info


def has_issue(info: dict) -> bool:
    return any(
        [
            info["sent_mismatch"],
            info["tok_mismatch"],
            info["form_nl"],
            info["lemma_nl"],
            info["text_nl"],
            info["collapsed_f"],
            info["collapsed_l"],
            info["new_qmark"],
            info["new_fffd"],
            info["new_space"],
        ]
    )


def main() -> None:
    raw_files = sorted(RAW_DIR.glob("UD_*/*-ud-*.conllu"))
    missing: list[str] = []
    flagged: list[tuple[str, dict]] = []
    masked: list[tuple[str, int, int]] = []

    for rp in raw_files:
        rel = rp.relative_to(RAW_DIR)
        mp = ROM_DIR / rel
        if not mp.exists():
            missing.append(str(rel))
            continue
        info = audit_pair(rp, mp)
        if has_issue(info):
            flagged.append((str(rel), info))
        if info["total_tokens"] and info["source_masked"] / info["total_tokens"] > 0.5:
            masked.append((str(rel), info["source_masked"], info["total_tokens"]))

    print(
        f"Checked {len(raw_files)} files | Missing: {len(missing)} | Flagged: {len(flagged)}"
    )
    if missing:
        print("\nMissing in romanized dir:")
        for m in missing:
            print(f"  {m}")

    if masked:
        print("\nSource-masked (>50% '_' already in raw — not a uroman bug):")
        for rel, n_mask, n_tot in masked:
            print(f"  {rel}: {n_mask}/{n_tot}")

    print(f"\nFlagged files ({len(flagged)}):")
    for rel, info in flagged:
        parts = []
        if info["sent_mismatch"]:
            parts.append(f"sents={info['sent_mismatch']}")
        if info["tok_mismatch"]:
            parts.append(f"tok_mismatch={info['tok_mismatch']}")
        if info["form_nl"]:
            parts.append(f"form_nl={info['form_nl']}/{info['total_tokens']}")
        if info["lemma_nl"]:
            parts.append(f"lemma_nl={info['lemma_nl']}/{info['total_tokens']}")
        if info["text_nl"]:
            parts.append(f"text_nl={info['text_nl']}")
        if info["collapsed_f"]:
            parts.append(f"collapsed_f={info['collapsed_f']}")
        if info["collapsed_l"]:
            parts.append(f"collapsed_l={info['collapsed_l']}")
        if info["new_qmark"]:
            parts.append(f"new_?={info['new_qmark']}")
        if info["new_fffd"]:
            parts.append(f"fffd={info['new_fffd']}")
        if info["new_space"]:
            parts.append(f"new_space={info['new_space']}")
        scripts = f" | scripts={dict(info['scripts'])}" if info["scripts"] else ""
        translit = (
            f" | MISC translit={info['misc_translit']}/{info['total_tokens']}"
            if info["misc_translit"]
            else ""
        )
        print(f"  {rel}: {', '.join(parts)}{scripts}{translit}")
        for ex in info["examples"][:3]:
            print(f"    e.g. {ex}")


if __name__ == "__main__":
    main()
