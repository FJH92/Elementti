"""Add publication credits to single-frame map and chart exports."""

from io import BytesIO
from math import isclose
from struct import pack
from unicodedata import normalize

from PIL import Image, PngImagePlugin

from .credits import CITATION, SOFTWARE, Credits

FORMATS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".tif": "TIFF", ".tiff": "TIFF"}
XMP_TAG = 700


def _ascii(text: str) -> str:
    # TIFF's baseline text fields use ASCII. The full Unicode values are in XMP.
    return normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def _basic_tags(credits: Credits) -> dict:
    return {270: _ascii(CITATION), 305: SOFTWARE, 315: _ascii(credits.author)}


def _jpeg(data: bytes, image: Image.Image, credits: Credits) -> bytes:
    # Leave the quantised coefficients and the JFIF resolution exactly as exported.
    if not data.startswith(b"\xff\xd8\xff\xe0") or [k for k, _ in image.applist] != ["APP0"]:
        raise ValueError("Choose the original JFIF export without additional image metadata.")
    end = 4 + int.from_bytes(data[4:6], "big")
    metadata = Image.Exif()
    for tag, value in _basic_tags(credits).items():
        metadata[tag] = value
    metadata[40093] = (credits.author + "\0").encode("utf-16-le")
    payloads = (metadata.tobytes(), b"http://ns.adobe.com/xap/1.0/\0" + credits.xmp())
    parts = [b"\xff\xe1" + pack(">H", len(block) + 2) + block for block in payloads]
    return data[:end] + b"".join(parts) + data[end:]


def _lossless(image: Image.Image, credits: Credits) -> bytes:
    # A new image buffer avoids carrying an earlier text block into the copy.
    pixels = Image.frombytes(image.mode, image.size, image.tobytes())
    options = {}
    if "dpi" in image.info:
        options["dpi"] = image.info["dpi"]
    if image.format == "PNG":
        metadata = PngImagePlugin.PngInfo()
        for key, value in (
            ("Author", credits.author),
            ("Organisation", credits.organisation),
            ("Software", SOFTWARE),
            ("Description", CITATION),
        ):
            metadata.add_itxt(key, value)
        metadata.add_itxt("XML:com.adobe.xmp", credits.xmp().decode("utf-8"))
        options["pnginfo"] = metadata
    else:
        options["tiffinfo"] = {**_basic_tags(credits), XMP_TAG: credits.xmp()}
        options["compression"] = "raw"
    with BytesIO() as output:
        pixels.save(output, format=image.format, **options)
        return output.getvalue()


def credited_image(data: bytes, extension: str, credits: Credits) -> bytes:
    """Return a credited image after checking its pixels, size, mode and resolution."""
    with Image.open(BytesIO(data)) as original:
        if original.format != FORMATS[extension] or getattr(original, "n_frames", 1) != 1:
            raise ValueError("Select one exported image with its original file extension.")
        if original.mode not in ("RGB", "RGBA", "L") or original.getexif().get(274, 1) != 1:
            raise ValueError("Only unrotated RGB, RGBA and grayscale exports are supported.")
        if original.info.get("icc_profile") or "transparency" in original.info:
            raise ValueError(
                "Choose an unedited Elementti export without a custom colour profile or key."
            )
        original.load()
        if original.format == "JPEG":
            copy = _jpeg(data, original, credits)
        else:
            copy = _lossless(original, credits)
        with Image.open(BytesIO(copy)) as result:
            if (
                result.size != original.size
                or result.mode != original.mode
                or result.tobytes() != original.tobytes()
            ):
                raise ValueError("The image pixels changed during preparation.")
            before = original.info.get("dpi", ())
            after = result.info.get("dpi", ())
            if len(before) != len(after) or not all(
                isclose(a, b, abs_tol=0.001) for a, b in zip(before, after)
            ):
                raise ValueError("The image resolution changed during preparation.")
            if credits.xmp() not in copy:
                raise ValueError("The publication credits could not be verified.")
        return copy
