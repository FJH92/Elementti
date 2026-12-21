"""Keep software citation and file authorship distinct in each format."""

import re
from dataclasses import dataclass
from hashlib import sha256
from xml.sax.saxutils import escape

from elementti.metadata import APP_CITATION_TEXT, APP_NAME, APP_VERSION

SOFTWARE = f"{APP_NAME} {APP_VERSION}"
CITATION = APP_CITATION_TEXT.replace("\n", " ")
DOI = CITATION.rsplit("https://doi.org/", 1)[1].rstrip(".")

# Link targets inside Office files also use forward slashes. Check user content separately.
LOCAL_PATH = re.compile(
    r"""(?<![a-z])[a-z]:[\\/]|\\\\[^\\]+\\|file:/|(?:^|[\s"',;=(])/(?:[^/\s]+/)+|~/""",
    re.I,
)
EMAIL = re.compile(r"[\w.+-]@[\w.-]+\.[a-z]{2,}", re.I)
FINGERPRINT = re.compile(r"\b[a-f0-9]{64}\b", re.I)


def check_text(text: str, where: str) -> None:
    """Stop if an obvious local path or email address would travel with a copy."""
    if (("/" in text or "\\" in text) and LOCAL_PATH.search(text)) or (
        "@" in text and EMAIL.search(text)
    ):
        raise ValueError(f"Review the local path or email address in {where} before copying.")


@dataclass(frozen=True)
class Credits:
    """Identify the person and organisation responsible for the selected files."""

    author: str
    organisation: str

    def __post_init__(self):
        for value in (self.author, self.organisation):
            if not value.strip() or len(value) > 200 or not value.isprintable():
                raise ValueError(
                    "Use a non-empty single line of up to 200 characters for each credit."
                )
            check_text(value, "the publication credits")

    def companion(self, filename: str, data: bytes) -> bytes:
        """Bind the citation to an unchanged CSV by name and SHA-256 digest."""
        return (
            f"File\t{filename}\n"
            f"SHA-256\t{sha256(data).hexdigest()}\n"
            f"Software\t{SOFTWARE}\n"
            f"Author\t{self.author}\n"
            f"Organisation\t{self.organisation}\n"
            f"Citation\t{CITATION}\n"
        ).encode("utf-8")

    def xmp(self) -> bytes:
        """Write Unicode image credits and the article identifier as XMP."""
        return (
            '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
            '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
            '<rdf:Description rdf:about="" xmlns:dc="http://purl.org/dc/elements/1.1/" '
            'xmlns:xmp="http://ns.adobe.com/xap/1.0/">'
            f"<xmp:CreatorTool>{escape(SOFTWARE)}</xmp:CreatorTool>"
            f"<dc:creator><rdf:Seq><rdf:li>{escape(self.author)}</rdf:li></rdf:Seq></dc:creator>"
            f"<dc:publisher><rdf:Bag><rdf:li>{escape(self.organisation)}</rdf:li></rdf:Bag></dc:publisher>"
            f"<dc:source>https://doi.org/{escape(DOI)}</dc:source>"
            '<dc:description><rdf:Alt><rdf:li xml:lang="x-default">'
            f"{escape(CITATION)}</rdf:li></rdf:Alt></dc:description>"
            "</rdf:Description></rdf:RDF></x:xmpmeta>"
        ).encode("utf-8")
