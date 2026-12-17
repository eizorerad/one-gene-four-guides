"""Shared helpers of the figure and table notebooks of the report "One gene, four guides".

One notebook makes one figure or one table. Its cells, in this order:

  1. a text cell that says in plain words what the picture or table shows;
  2. imports, then `figstyle.use_style()`;
  3. `figstyle.read_input(name, columns=[...])` for every saved result table it needs: the file in
     data/ is compared with its sha256 in data/inputs.tsv before it is read;
  4. `figstyle.asserted(key, found, stated, where)` for every number that the picture, its caption
     or the text will state: the value found in the table against the stated value, typed once;
  5. the drawing at its printed size, then `figstyle.finish(fig, name, width_mm, height_mm)`, or
     for a table `figstyle.write_table(frame, name)`;
  6. `figstyle.write_record(...)`.

A notebook computes nothing new: it selects, counts, sorts and draws saved results.

The look: Computer Modern (cmr10) for text, mathtext with the `cm` set for what cmr10 lacks (write
MINUS, TIMES, RHO, or `signed(...)`), all text black, type of 7.5 pt or more, white background,
300 dpi, no tight bounding box, so that the size in pixels is exact and the picture is placed at
scale 1. A sub- or superscript in mathtext is drawn at 0.7 of its size: write "log2", not a
subscript, and on a logarithmic axis set plain tick labels with `plain_ticks` (the default labels
are powers of ten with a small exponent). For bold text use `bold(size)`: cmr10 has no bold cut.

Drawing helpers: `new_figure(width_mm, height_mm)`, `axes_mm(fig, left, bottom, width, height)`,
`panel_letter(ax, 'a')`, `plain_ticks(axis, values)`, `signed(value, decimals)`, `bold(size)`, the
greys BLACK, DARK_GREY, MID_GREY, LIGHT_GREY. `finish` stops the notebook and lists every text that
leaves the frame, touches another text, is not black or is smaller than 7.5 pt.

After a notebook was executed and saved, `python figstyle.py complete <name>` finds the output
that holds the picture, writes its bytes unchanged to ../source/figures/<name>.png and writes the
cell and the output index into records/<name>.json.
"""
import base64
import csv
import gzip
import hashlib
import io
import json
import numbers
import os
import platform
import struct
import sys
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy
import pandas
import PIL
import PIL.Image
from matplotlib import colors, font_manager
from matplotlib.text import Text

MM_PER_INCH = 25.4
SAVE_DPI = 300
PNG_COMPRESS = 6                 # the default level of the PNG writer
SMALLEST_PT = 7.5                # no type below this size
TICK_PT, LABEL_PT, LETTER_PT = 7.5, 8.0, 9.0
SHRINK = 0.7                     # mathtext draws sub- and superscripts at this share of the size
EDGE_PX = 0.5                    # tolerance of the layout checks, in pixels

BLACK, DARK_GREY, MID_GREY, LIGHT_GREY, WHITE = 'black', '0.35', '0.60', '0.85', 'white'
MINUS, TIMES, RHO, GEQ, LEQ, DOT = r'$-$', r'$\times$', r'$\rho$', r'$\geq$', r'$\leq$', r'$\cdot$'
MINUS_SIGN = '\u2212'

DATA_DIR, RECORD_DIR = 'data', 'records'
FIGURE_DIR = os.path.join('..', 'source', 'figures')
TABLE_DIR = os.path.join('..', 'source', 'tables')
SEQUENCE_COLUMNS = ('spacer', 'protospacer', 'hg38_spacer_pam', 'pam')
KINDS = ('figure', 'table')
PNG_MIME = 'image/png'

STYLE = {
    'font.family': 'serif', 'font.serif': ['cmr10'], 'font.size': LABEL_PT,
    'mathtext.fontset': 'cm', 'axes.formatter.use_mathtext': True, 'axes.unicode_minus': False,
    'text.color': BLACK, 'axes.labelcolor': BLACK, 'axes.edgecolor': BLACK,
    'xtick.color': BLACK, 'ytick.color': BLACK,
    'axes.labelsize': LABEL_PT, 'axes.titlesize': LABEL_PT, 'legend.fontsize': TICK_PT,
    'xtick.labelsize': TICK_PT, 'ytick.labelsize': TICK_PT,
    'axes.linewidth': 0.6, 'lines.linewidth': 0.8, 'patch.linewidth': 0.6, 'hatch.linewidth': 0.5,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.8, 'ytick.major.size': 2.8,
    'xtick.minor.width': 0.5, 'ytick.minor.width': 0.5, 'xtick.minor.size': 1.6, 'ytick.minor.size': 1.6,
    'axes.spines.top': False, 'axes.spines.right': False,
    'legend.frameon': False, 'legend.handlelength': 1.4,
    'figure.facecolor': WHITE, 'axes.facecolor': WHITE, 'savefig.facecolor': WHITE,
    'figure.dpi': SAVE_DPI, 'savefig.dpi': SAVE_DPI,
}

_INPUTS_READ = []                # the log of read_input: one entry per file, in reading order


# ---------------------------------------------------------------- small tools

def sha256_of(data):
    """sha256 of bytes, as hexadecimal text."""
    return hashlib.sha256(data).hexdigest()


def pixels_of(length_mm):
    """Whole pixels of a length in mm at 300 dpi (160 mm is 1,890 pixels)."""
    return int(round(length_mm / MM_PER_INCH * SAVE_DPI))


def _inches_for(pixels):
    """Inches that the renderer turns into exactly this many pixels."""
    inches = pixels / SAVE_DPI
    while int(inches * SAVE_DPI) < pixels:
        inches = float(numpy.nextafter(inches, numpy.inf))
    return inches


def _png_size(data):
    """[width, height] in pixels, read from the header of PNG bytes."""
    if data[:8] != b'\x89PNG\r\n\x1a\n':
        raise ValueError('not PNG bytes')
    return list(struct.unpack('>II', data[16:24]))


def _font_file(name):
    return os.path.join(matplotlib.get_data_path(), 'fonts', 'ttf', name)


def bold(size=LABEL_PT):
    """Computer Modern bold at this size, for `fontproperties=` of a text."""
    return font_manager.FontProperties(fname=_font_file('cmb10.ttf'), size=size)


def as_printed(found, like):
    """A number written the way `like` is written: sign, thousands comma, decimals, per cent sign."""
    body = like.rstrip('%')
    decimals = len(body.split('.')[1]) if '.' in body else 0
    spec = ('+' if body.startswith('+') else '') + (',' if ',' in body else '') + '.%df' % decimals
    return format(found, spec) + like[len(body):]


def signed(value, decimals, plus=True):
    """A signed number for a text of a figure, with a true minus sign: '+0.434', '$-$0.086'."""
    text = format(abs(value), '.%df' % decimals)
    if value < 0 and float(text) != 0:
        return MINUS + text
    return ('+' if plus and float(text) != 0 else '') + text


# ---------------------------------------------------------------- style and figure

def use_style():
    """Set the look of every figure of the report (see the top of this file)."""
    matplotlib.rcParams.update(STYLE)


def new_figure(width_mm, height_mm):
    """An empty white figure of this printed size; add axes with `axes_mm`."""
    use_style()
    size = (_inches_for(pixels_of(width_mm)), _inches_for(pixels_of(height_mm)))
    return plt.figure(figsize=size, dpi=SAVE_DPI, facecolor=WHITE)


def axes_mm(fig, left_mm, bottom_mm, width_mm, height_mm, **options):
    """Axes placed in mm from the left and the bottom edge of the figure."""
    wide, high = (side * MM_PER_INCH for side in fig.get_size_inches())
    return fig.add_axes([left_mm / wide, bottom_mm / high, width_mm / wide, height_mm / high], **options)


def panel_letter(ax, letter, x_mm=0.0, y_mm=1.5):
    """'(a)' in bold 9 pt above the top left corner of the axes; shift it with x_mm and y_mm."""
    points = 72 / MM_PER_INCH
    return ax.annotate('(%s)' % letter, xy=(0, 1), xycoords='axes fraction',
                       xytext=(x_mm * points, y_mm * points), textcoords='offset points',
                       ha='left', va='bottom', color=BLACK, fontproperties=bold(LETTER_PT),
                       annotation_clip=False)


def plain_ticks(axis, values, decimals=0):
    """Ticks at these values with plain labels ('1,000', not a power of ten); no minor labels.

    `axis` is `ax.xaxis` or `ax.yaxis`. A negative value gets a true minus sign.
    """
    from matplotlib.ticker import NullFormatter
    labels = [(MINUS if value < 0 else '') + format(abs(value), ',.%df' % decimals) for value in values]
    axis.set_ticks(list(values))
    axis.set_ticklabels(labels)
    axis.set_minor_formatter(NullFormatter())


# ---------------------------------------------------------------- inputs

def _listed_inputs():
    """name -> row of data/inputs.tsv (name, sha256, bytes, what)."""
    with open(os.path.join(DATA_DIR, 'inputs.tsv'), encoding='utf-8', newline='') as handle:
        return {row['name']: row for row in csv.DictReader(handle, delimiter='\t')}


def _checked_input(name):
    """(bytes of data/<name>, its row of data/inputs.tsv) after the sha256 and the size were compared."""
    listed = _listed_inputs()
    if name not in listed:
        raise KeyError('%s is not in data/inputs.tsv' % name)
    with open(os.path.join(DATA_DIR, name), 'rb') as handle:
        data = handle.read()
    if sha256_of(data) != listed[name]['sha256'] or len(data) != int(listed[name]['bytes']):
        raise ValueError('data/%s is not the file that data/inputs.tsv lists' % name)
    return data, listed[name]


def _table_from(name, data, columns, options):
    banned = [column for column in columns if column in SEQUENCE_COLUMNS]
    if banned:
        raise ValueError('sequence columns are not read: %s' % banned)
    raw = gzip.decompress(data) if name.endswith('.gz') else data
    separator = '\t' if '.tsv' in name else ','
    frame = pandas.read_csv(io.BytesIO(raw), sep=separator, usecols=list(columns), **options)
    return frame[list(columns)]


def read_input(name, columns=None, **options):
    """A saved result table of data/: a DataFrame with the named columns, or the content of a JSON file.

    The file is compared with its sha256 in data/inputs.tsv first. For a table the columns must be
    named; sequence columns are refused. Other options go to pandas.read_csv. Every file read is
    logged for the record (`inputs_read`).
    """
    data, listed = _checked_input(name)
    if name.endswith('.json'):
        content, rows, used = json.loads(data.decode('utf-8')), None, None
    else:
        if not columns:
            raise ValueError('name the columns of %s that the notebook needs' % name)
        content = _table_from(name, data, columns, options)
        rows, used = len(content), list(columns)
    _INPUTS_READ.append({'file': name, 'sha256': listed['sha256'], 'rows': rows, 'columns_used': used})
    print('read data/%s: %s; sha256 %s, equal to data/inputs.tsv'
          % (name, 'JSON' if rows is None else '%d rows, columns %s' % (rows, ', '.join(used)),
             listed['sha256'][:16]))
    return content


def inputs_read():
    """What `read_input` has read so far, one entry per file, for the record."""
    files = []
    for entry in _INPUTS_READ:
        if entry['file'] not in [kept['file'] for kept in files]:
            files.append(dict(entry))
    return files


# ---------------------------------------------------------------- numbers

def _plain(value):
    if isinstance(value, (list, tuple)):
        return ', '.join(str(item) for item in value)
    return str(value)


def asserted(key, found, stated, where):
    """Compare a value found in a table with the stated value; returns the entry for the record.

    `stated` is typed once in the notebook, as the report prints it: '9', '32.5', '+0.41',
    '5,062', '-0.086', '16%'. A number found is written in the same way (sign, thousands comma,
    decimals) and must then be equal. Whole numbers, words and lists are compared as they are.
    `where` names the data file and the column.
    """
    is_number = isinstance(found, numbers.Real) and not isinstance(found, bool)
    if is_number and isinstance(stated, str):
        value = stated.replace(MINUS_SIGN, '-')
        shown = as_printed(found, value)
    elif is_number and not isinstance(found, numbers.Integral):
        raise TypeError('%s: type the stated value as text, with the decimals it is printed with' % key)
    else:
        value, shown = _plain(stated), _plain(found)
    assert shown == value, '%s: the data give %s, stated %s (%s)' % (key, shown, value, where)
    print('ok   %s = %s   [%s]' % (key, value, where))
    return {'key': key, 'value': value, 'where': where}


# ---------------------------------------------------------------- checks of a figure

def _ticks_not_drawn(fig):
    """ids of the labels of ticks that lie outside the axis range (they exist but are not drawn)."""
    hidden = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            low, high = sorted(axis.get_view_interval())
            slack = 1e-9 * max(abs(low), abs(high), 1e-300)
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not low - slack <= tick.get_loc() <= high + slack:
                    hidden.update((id(tick.label1), id(tick.label2)))
    return hidden


def _printed_size(item):
    """Type size in pt as printed: mathtext with a sub- or superscript counts at 0.7 of its size."""
    text, size = item.get_text(), float(item.get_fontsize())
    maths = text.split('$')[1::2]
    return size * SHRINK if any('_' in part or '^' in part for part in maths) else size


def shown_texts(fig):
    """(text, type size in pt, is black, box in pixels) of every text that the figure shows."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    hidden = _ticks_not_drawn(fig)
    found = []
    for item in fig.findobj(Text):
        if id(item) in hidden or not item.get_visible() or not item.get_text().strip():
            continue
        black = colors.to_rgba(item.get_color()) == (0.0, 0.0, 0.0, 1.0) and item.get_alpha() in (None, 1, 1.0)
        found.append((item.get_text(), _printed_size(item), black, item.get_window_extent(renderer)))
    return found


def _crossing(first, second):
    return (first.x0 + EDGE_PX < second.x1 and second.x0 + EDGE_PX < first.x1
            and first.y0 + EDGE_PX < second.y1 and second.y0 + EDGE_PX < first.y1)


def text_problems(texts, frame):
    """What is wrong with the texts of a figure: outside the frame, on one another, not black, too small."""
    problems = ['text leaves the figure: %r' % text for text, _, _, box in texts
                if box.x0 < frame.x0 - EDGE_PX or box.x1 > frame.x1 + EDGE_PX
                or box.y0 < frame.y0 - EDGE_PX or box.y1 > frame.y1 + EDGE_PX]
    problems += ['texts run into one another: %r and %r' % (first[0], second[0])
                 for place, first in enumerate(texts) for second in texts[place + 1:]
                 if _crossing(first[3], second[3])]
    problems += ['text is not black: %r' % text for text, _, black, _ in texts if not black]
    problems += ['type of %.2f pt (below %.1f pt): %r' % (size, SMALLEST_PT, text)
                 for text, size, _, _ in texts if size < SMALLEST_PT - 1e-9]
    return problems


def _font_problems(caught):
    """Warnings of the drawing that speak of a missing glyph or of the font."""
    words = sorted({str(item.message) for item in caught})
    return ['warning while drawing: %s' % text for text in words
            if 'Glyph' in text or 'glyph' in text or 'cmr10' in text or 'font' in text.lower()]


def _png_of(fig):
    """The drawn figure as PNG bytes at 300 dpi: RGB, no tight box, no text in the file's metadata."""
    pixels = numpy.asarray(fig.canvas.buffer_rgba())
    if int(pixels[..., 3].min()) != 255:
        raise ValueError('the figure has transparent pixels; give it a white background')
    buffer = io.BytesIO()
    PIL.Image.fromarray(pixels).convert('RGB').save(buffer, format='PNG', dpi=(SAVE_DPI, SAVE_DPI),
                                                    compress_level=PNG_COMPRESS)
    return buffer.getvalue()


def finish(fig, name, width_mm, height_mm):
    """Check the figure, turn it into a 300 dpi PNG in memory, close it and show the PNG.

    Checked: every text inside the frame, no text on another text, all text black, no type below
    7.5 pt, no missing glyph, the size in pixels. The image under the cell is the picture of the
    report, byte for byte. Returns what the record keeps about it.
    """
    from IPython.display import Image, display
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        texts = shown_texts(fig)
        data = _png_of(fig)
    plt.close(fig)
    problems = text_problems(texts, fig.bbox) + _font_problems(caught)
    wanted = [pixels_of(width_mm), pixels_of(height_mm)]
    if _png_size(data) != wanted:
        problems.append('%s pixels, wanted %s' % (_png_size(data), wanted))
    assert not problems, '%s:\n  ' % name + '\n  '.join(problems)
    # Retain all text embedded in each raster graphic for word counting.
    with open(os.path.join(RECORD_DIR, name + '.txt'), 'w', encoding='utf-8') as stream:
        for text, _, _, _ in texts:
            print(text, file=stream)
    sizes = sorted({round(size, 2) for _, size, _, _ in texts})
    display(Image(data=data))
    print('%s: %d x %d pixels = %g x %g mm at %d dpi; %d texts, all black, type sizes %s pt; sha256 %s'
          % (name, wanted[0], wanted[1], width_mm, height_mm, SAVE_DPI, len(texts), sizes, sha256_of(data)))
    return {'name': name, 'sha256': sha256_of(data), 'pixels': wanted, 'mm': [width_mm, height_mm],
            'dpi': SAVE_DPI, 'smallest_type_pt': sizes[0] if sizes else None, 'type_sizes_pt': sizes,
            'text_objects': len(texts)}


# ---------------------------------------------------------------- tables

def _table_problems(frame):
    cells = [str(column) for column in frame.columns] + [cell for row in frame.values.tolist() for cell in row]
    problems = ['column %r holds a value that is not text' % column for column in frame.columns
                if not all(isinstance(cell, str) for cell in frame[column])]
    problems += ['a cell holds a line break or a true minus sign: %r' % cell for cell in cells
                 if isinstance(cell, str) and ('\n' in cell or MINUS_SIGN in cell)]
    return problems


def write_table(frame, name):
    """Write a table of the report as ../source/tables/<name>.csv, print it and its sha256.

    Every cell is text: the notebook formats each number as the report prints it (fixed decimals,
    thousands comma, a plain hyphen for a negative number). Returns what the record keeps.
    """
    problems = _table_problems(frame)
    assert not problems, '%s:\n  ' % name + '\n  '.join(problems)
    buffer = io.StringIO(newline='')
    writer = csv.writer(buffer, lineterminator='\n', quoting=csv.QUOTE_MINIMAL)
    writer.writerow(list(frame.columns))
    writer.writerows(frame.values.tolist())
    data = buffer.getvalue().encode('utf-8')
    os.makedirs(TABLE_DIR, exist_ok=True)
    with open(os.path.join(TABLE_DIR, name + '.csv'), 'wb') as handle:
        handle.write(data)
    print(frame.to_string(index=False))
    print('\n%s: %d rows, %d columns, written as source/tables/%s.csv; sha256 %s'
          % (name, len(frame), len(frame.columns), name, sha256_of(data)))
    return {'name': name, 'sha256': sha256_of(data), 'rows': len(frame),
            'columns': [str(column) for column in frame.columns]}


# ---------------------------------------------------------------- records

def software():
    """Versions of what made the picture or the table."""
    return {'python': platform.python_version(), 'numpy': numpy.__version__, 'pandas': pandas.__version__,
            'matplotlib': matplotlib.__version__, 'pillow': PIL.__version__}


def _record_path(name):
    return os.path.join(RECORD_DIR, name + '.json')


def _write_json(path, content):
    with open(path, 'w', encoding='utf-8') as handle:
        json.dump(content, handle, indent=1, ensure_ascii=False)
        handle.write('\n')


def write_record(name, kind, inputs, numbers, made, what):
    """Write records/<name>.json: what was read, which numbers were compared, what was made.

    `inputs` is `inputs_read()`, `numbers` the list of entries that `asserted` returned, `made`
    what `finish` or `write_table` returned, `what` one sentence on the picture or table. No time
    is written, so a second run gives the same record. The cell and the output index are added
    by `complete_record` once the executed notebook is saved.
    """
    keys = [entry['key'] for entry in numbers]
    assert kind in KINDS, 'kind is one of %s' % (KINDS,)
    assert made['name'] == name, 'the record of %s cannot keep what was made as %s' % (name, made['name'])
    assert inputs, 'no input was read with read_input'
    assert len(set(keys)) == len(keys), 'a key stands twice: %s' % sorted(key for key in set(keys) if keys.count(key) > 1)
    folder, suffix = ('figures', '.png') if kind == 'figure' else ('tables', '.csv')
    record = dict({'name': name, 'kind': kind, 'what': what, 'notebook': name + '.ipynb',
                   'cell_id': None, 'output_index': None, 'file': 'source/%s/%s%s' % (folder, name, suffix)},
                  **{key: value for key, value in made.items() if key != 'name'})
    record = dict(record, inputs=list(inputs), numbers_asserted=list(numbers), software=software())
    os.makedirs(RECORD_DIR, exist_ok=True)
    _write_json(_record_path(name), record)
    print('written: records/%s.json (%s; %d input file(s), %d number(s) compared; sha256 of the %s %s...)'
          % (name, kind, len(inputs), len(numbers), kind, made['sha256'][:16]))
    print('software:', record['software'])
    return record


def _output_bytes(output):
    """PNG bytes of an image output of a saved notebook, or None."""
    payload = output.get('data', {}).get(PNG_MIME)
    if payload is None:
        return None
    return base64.b64decode(payload if isinstance(payload, str) else ''.join(payload))


def _output_text(output):
    text = output.get('text', '')
    return text if isinstance(text, str) else ''.join(text)


def _places(book, record):
    """(cell id, output index, PNG bytes or None) of every output that holds what the record names."""
    found = []
    for cell in book.get('cells', []):
        for index, output in enumerate(cell.get('outputs', [])):
            data = _output_bytes(output)
            if record['kind'] == 'figure' and data is not None and sha256_of(data) == record['sha256']:
                found.append((cell.get('id'), index, data))
            elif record['kind'] == 'table' and record['sha256'] in _output_text(output):
                found.append((cell.get('id'), index, None))
    return found


def complete_record(name):
    """Tie the record to the saved notebook; for a figure write the PNG bytes of the output as they are."""
    with open(_record_path(name), encoding='utf-8') as handle:
        record = json.load(handle)
    with open(name + '.ipynb', encoding='utf-8') as handle:
        places = _places(json.load(handle), record)
    if len(places) != 1:
        raise ValueError('%s: %d outputs of the notebook hold the %s of the record, wanted 1'
                         % (name, len(places), record['kind']))
    cell_id, index, data = places[0]
    if data is not None:
        os.makedirs(FIGURE_DIR, exist_ok=True)
        with open(os.path.join(FIGURE_DIR, name + '.png'), 'wb') as handle:
            handle.write(data)
    _write_json(_record_path(name), dict(record, cell_id=cell_id, output_index=index))
    print('%s: %s of cell %s, output %d; %s; record completed'
          % (name, record['kind'], cell_id, index,
             'bytes written unchanged as %s' % record['file'] if data is not None else record['file']))


def main(arguments):
    if len(arguments) < 2 or arguments[0] != 'complete':
        print('usage: python figstyle.py complete NAME [NAME ...]   (run in the folder of the notebooks)')
        return 2
    for name in arguments[1:]:
        complete_record(name)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))

# Guide identities throughout both documents. Labels remain black.
GUIDE_COLOURS = {'g1': '#1764A3', 'g2': '#CD5515', 'g3': '#007F70', 'g4': '#824494'}
