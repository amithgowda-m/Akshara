# Akshara (PadaKosha) rules for AI coding agents
Read CLAUDE.md and docs/PRD.md (section 4 = file contracts, section 2 = who owns what) before writing code.
1. Never tokenize Kannada yourself: use src.common.tokenizer (tokenize, kannada_words).
   Python re \w does not match Kannada vowel signs or the virama and splits words.
2. Do not edit src/common/ unless the user asks.
3. Never modify data/raw/. Every data change is a script.
4. Stream big files line by line with src.common.io_utils.read_lines; never f.read() a corpus.
5. Every script: argparse CLI with input/output paths, safe to re-run, wrapped in StageLog.
6. Every script must run on data/sample/kn_sample.txt in seconds before real data.
7. Tests in tests/ for Kannada-specific logic; pytest must pass before commit.
8. UTF-8, LF, NFC for every text file (open(..., encoding="utf-8", newline="\n")).
9. Matplotlib cannot shape Kannada: English axis labels, Kannada examples in tables.
10. Seed 42. Log every model experiment (steps 9-14) as a row in runs.csv.
11. Clear code over clever code: the team must explain every line in the viva.
