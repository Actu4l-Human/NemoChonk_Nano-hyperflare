"""Deterministic PNG probes and explicitly prepared public-domain photographs."""
from collections.abc import Iterator
import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from PIL import Image, ImageDraw

from workloads import Case


# https://scikit-image.org/docs/0.25.x/api/skimage.data.html
# CC0 by Stefan van der Walt and Rachel Michetti, then public domain by SpaceX.
_SOURCE = 'https://raw.githubusercontent.com/scikit-image/scikit-image/v0.25.2/skimage/data/'
_PHOTOS = (
    ('chelsea.png', '596aa1e7cb875eb79f437e310381d26b338a81c2da23439704a73c4651e8c4bb',
     'Which animal is in this close-up? A) dog B) fox C) cat D) rabbit.', 'C'),
    ('coffee.png', 'cc02f8ca188b167c775a7101b5d767d1e71792cf762c33d6fa15a4599b5a8de7',
     'From the center of the cup, which way does its handle point in the image? '
     'A) lower left B) lower right C) upper right D) upper left.', 'A'),
    ('rocket.jpg', 'c2dd0de7c538df8d111e479619b129464d0269d0ae5fd18ca91d33a7fdfea95c',
     'How many tall lattice towers flank the central vehicle? Include towers cropped by the frame. '
     'A) one B) two C) three D) four.', 'D'),
)


def _verified_photo(path: Path, digest: str) -> bytes:
    with path.open('rb') as src:
        data = src.read(512 * 1024)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'SHA256 mismatch: {path}')
    return data


def prepare_photos(data_dir: Path) -> None:
    cache = data_dir / 'photos'
    cache.mkdir(parents=True, exist_ok=True)
    for name, digest, *_ in _PHOTOS:
        path = cache / name
        if path.exists():
            _verified_photo(path, digest)
            continue
        with TemporaryDirectory(dir=cache) as temp:
            download = Path(temp) / name
            with urlopen(_SOURCE + name, timeout=30) as response:
                download.write_bytes(response.read(512 * 1024))
            _verified_photo(download, digest)
            download.replace(path)


def _case(group, key, prompt, answer, image):
    def score(text):
        if not isinstance(text, str):
            return False
        return (text.strip().casefold() if group == 'colors' else text.strip()) == answer

    buffer = BytesIO()
    image.save(buffer, 'PNG')
    return Case(group, key, prompt, score, buffer.getvalue())


def _ocr():
    image = Image.new('RGB', (480, 420), '#fffdf4')
    draw = ImageDraw.Draw(image)
    draw.text((240, 40), 'CREEK MARKET', 'black', anchor='mm', font_size=36)
    draw.text((240, 85), 'Register 03    Order 4892', 'black', anchor='mm', font_size=23)
    for y in (115, 275):
        draw.line((35, y, 445, y), 'black', width=2)
    for y, item, price in ((140, 'Rye bread', '4.25'), (200, 'Strawberries', '6.50'),
                           (290, 'Tax', '0.86'), (350, 'TOTAL', '11.61')):
        draw.text((35, y), item, 'black', font_size=30)
        draw.text((445, y), price, 'black', anchor='ra', font_size=30)
    yield _case('ocr', 'ocr_receipt', 'What is the printed tax amount? Return only the number '
                'with two decimal places.', '0.86', image)

    image = Image.new('RGB', (640, 320), 'white')
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 640, 72), '#163860')
    draw.text((26, 12), 'BOARDING PASS', 'white', font_size=36)
    draw.text((26, 96), 'Portland  /  San Diego', '#163860', font_size=44)
    for x, label, value in ((28, 'FLIGHT', 'SK 527'), (212, 'BOARDS', '14:35'),
                            (385, 'GATE', 'B19'), (522, 'SEAT', '24F')):
        draw.text((x, 190), label, '#475873', font_size=23)
        draw.text((x, 230), value, 'black', font_size=39)
    yield _case('ocr', 'ocr_ticket', 'What time does boarding begin? Return only HH:MM.', '14:35', image)

    image = Image.new('RGB', (560, 320), '#ededeb')
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((16, 16, 544, 304), radius=20, outline='black', width=4)
    draw.text((48, 38), 'PUMP ASSEMBLY', 'black', font_size=34)
    draw.line((48, 98, 510, 98), 'black', width=2)
    for y, label, value in ((116, 'Model', 'QX-82'), (172, 'Serial', 'TK-7439'), (228, 'Lot', 'HC-3652')):
        draw.text((48, y), label, '#424242', font_size=30)
        draw.text((264, y), value, 'black', font_size=34)
    yield _case('ocr', 'ocr_label', 'Copy only the serial number exactly as printed, including the hyphen.',
                'TK-7439', image)


def _charts():
    for title, counts in (('Daily deliveries', (20, 50, 10, 40, 30, 60)),
                          ('Open tickets', (20, 50, 40, 10, 20, 60))):
        image = Image.new('RGB', (640, 420), 'white')
        draw = ImageDraw.Draw(image)
        draw.text((320, 32), title, 'black', anchor='mm', font_size=32)
        for value in range(0, 61, 10):
            y = 360 - value * 4
            draw.line((66, y, 616, y), '#b3bcc7', width=2)
            draw.text((50, y), str(value), 'black', anchor='rm', font_size=23)
        points = [(110 + i * 90, 360 - count * 4) for i, count in enumerate(counts)]
        for (x, _), day in zip(points, ('Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat')):
            draw.text((x, 390), day, 'black', anchor='mm', font_size=24)
        if title == 'Daily deliveries':
            for x, y in points:
                draw.rectangle((x - 28, y, x + 28, 360), '#137675')
            yield _case('chart', 'chart_compare', 'How many more deliveries were made on Tuesday '
                        'than on Wednesday? Return only the integer.', '40', image)
        else:
            draw.line(points, '#942e50', width=5)
            for x, y in points:
                draw.ellipse((x - 8, y - 8, x + 8, y + 8), '#942e50')
            yield _case('chart', 'chart_trend', 'Which day saw the largest drop in open tickets '
                        'compared with the previous day? Copy only its three-letter label.', 'Thu', image)

    image = Image.new('RGB', (640, 360), 'white')
    draw = ImageDraw.Draw(image)
    rows = [('Branch', 'Sent', 'Returned', 'Pending'), ('Cedar', '148', '17', '24'),
            ('Elm', '239', '35', '19'), ('Willow', '162', '26', '12'), ('Oak', '115', '18', '21')]
    for row, values in enumerate(rows):
        y = 20 + row * 64
        draw.rectangle((12, y, 628, y + 64), '#dbe9f5' if row % 2 == 0 else 'white')
        for x, value in zip((92, 240, 386, 542), values):
            draw.text((x, y + 32), value, '#14263d', anchor='mm', font_size=28)
    yield _case('chart', 'chart_total', 'What is the sum of the Returned values for Cedar and Willow? '
                'Return only the integer.', '43', image)


def _spatial():
    image = Image.new('RGB', (540, 400), 'white')
    draw = ImageDraw.Draw(image)
    for x, y in ((60, 75), (236, 55), (158, 207), (425, 195), (310, 327)):
        draw.ellipse((x - 36, y - 36, x + 36, y + 36), 'blue')
    for x, y in ((380, 80), (52, 308), (461, 336)):
        draw.ellipse((x - 36, y - 36, x + 36, y + 36), 'orange')
    for x, y in ((296, 173), (485, 65), (170, 331)):
        draw.rectangle((x - 34, y - 34, x + 34, y + 34), 'blue')
    yield _case('spatial', 'spatial_count', 'How many blue circles are there? Return only the integer.',
                '5', image)

    image = Image.new('RGB', (560, 400), 'white')
    draw = ImageDraw.Draw(image)
    draw.rectangle((40, 40, 275, 275), '#f2b521')
    draw.ellipse((165, 75, 425, 335), '#1660c3')
    draw.polygon(((270, 365), (395, 135), (520, 365)), '#d53842')
    yield _case('spatial', 'spatial_layers', 'Which shape covers part of one shape and is partly covered '
                'by another? A) triangle B) circle C) square. Return only the uppercase letter.', 'B', image)

    image = Image.new('RGB', (400, 400), 'white')
    draw = ImageDraw.Draw(image)
    for i, letter in enumerate('TKPRXGAFN'):
        x, y = 20 + i % 3 * 120, 20 + i // 3 * 120
        draw.rectangle((x, y, x + 120, y + 120), 'orange' if letter == 'N' else 'white', 'black', 3)
        draw.text((x + 60, y + 60), letter, 'black', anchor='mm', font_size=55)
    yield _case('spatial', 'spatial_move', 'Start in the orange cell. Move one cell up and two cells '
                'left. Return only the uppercase letter in the destination cell.', 'R', image)


def vision_cases(data_dir: Path) -> Iterator[Case]:
    prompt = 'What is the dominant color of this image? Return only its common English color name, one word.'
    for i, color in enumerate(('blue', 'red', 'green', 'yellow'), 1):
        yield _case('colors', f'color_{i}', prompt, color, Image.new('RGB', (384, 384), color))
    yield from _ocr()
    yield from _charts()
    yield from _spatial()
    for i, (name, digest, question, answer) in enumerate(_PHOTOS, 1):
        data = _verified_photo(data_dir / 'photos' / name, digest)
        with Image.open(BytesIO(data)) as image:
            image.load()
            image.info.clear()  # Strip source comments, profiles and XMP before sending pixels.
            yield _case('photo', f'photo_{i}', question + ' Return only the uppercase letter.', answer, image)
