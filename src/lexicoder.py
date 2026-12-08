"""Read Young and Soroka's LSD2015 archive for non-commercial academic use."""

import hashlib
import io
import re
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile


ARCHIVE = Path(__file__).resolve().parents[1] / "data/raw/LSDaug2015.zip"
URL = "https://www.snsoroka.com/s/LSDaug2015.zip"
SHA256 = "07416e15df7d04b3a3e0ff553a704fb16d25340ce045eda2a7ddecb53fe18907"


def load_dictionary():
    """Keep the original archive in the git-ignored raw folder."""
    if ARCHIVE.exists():
        data = ARCHIVE.read_bytes()
    else:
        print("Downloading the Lexicoder Sentiment Dictionary (August 2015)...", flush=True)
        try:
            with urlopen(URL, timeout=60) as response:
                data = response.read()
        except OSError as error:
            raise RuntimeError(f"Download {URL} to {ARCHIVE} and run again.") from error
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError(f"Unexpected dictionary archive. Check the August 2015 ZIP at {ARCHIVE}.")

    exact, prefixes = {}, {}
    with ZipFile(io.BytesIO(data)) as archive:
        for name in ("LSD2015.lc3", "LSD2015_NEG.lc3"):
            for line in archive.read("LSDaug2015/" + name).decode("ascii").splitlines():
                line = line.strip()
                if line.startswith("+"):
                    category = line[1:].split("#")[0]
                elif line:
                    # LSD wildcards only occur at the end of the final word.
                    lookup = prefixes if line.endswith("*") else exact
                    lookup[line.rstrip("*")] = category

    if not ARCHIVE.exists():
        ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
        temporary = ARCHIVE.with_suffix(".zip.part")
        temporary.write_bytes(data)
        temporary.replace(ARCHIVE)
    return exact, prefixes


def match_phrase(phrase, exact, prefixes):
    if phrase in exact:
        return exact[phrase]
    # A wildcard cannot consume a following word.
    last_word_start = phrase.rfind(" ") + 1
    for length in range(len(phrase), last_word_start, -1):
        key = phrase[:length]
        if key in prefixes:
            return prefixes[key]
    return None


def count_matches(text, dictionary):
    """Take the longest match once, including any negation in that phrase."""
    exact, prefixes = dictionary
    counts = dict(positive=0, negative=0, neg_positive=0, neg_negative=0)
    covered = set()
    text = str(text).lower().replace("’", "'")
    for clause in re.split(r"[.!?,;:\n]+", text):
        words = re.findall(r"[a-z]+(?:'[a-z]+)*", clause)
        start = 0
        while start < len(words):
            # The longest entry in the August 2015 release has five words.
            for end in range(min(start + 5, len(words)), start, -1):
                phrase = " ".join(words[start:end])
                category = match_phrase(phrase, exact, prefixes)
                first = words[start]
                if not category and (first.endswith("n't") or first in {"no", "never", "cannot", "without"}):
                    phrase = " ".join(["not"] + words[start + 1:end])
                    category = match_phrase(phrase, exact, prefixes)
                if category:
                    counts[category] += 1
                    covered.update(re.findall(r"\b[a-z][a-z]+\b", " ".join(words[start:end])))
                    start = end
                    break
            else:
                start += 1
    return counts, covered
