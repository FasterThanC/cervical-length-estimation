#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Data check for cervical length (CL) regression.

Reads train.parquet and test.parquet and prints counts and summary numbers about
the manual CL labels (column CL_manual).

It prints no rows, no IDs, no dates and no file paths. Counts from 1 to 4 are
shown as "<5", and percentiles are only shown for 20 or more values.

Run on NGC from the repo folder:
    python cl_data_audit.py                 # reads ../train.parquet and ../test.parquet
    python cl_data_audit.py /some/folder    # reads the two files from another folder

One exam = one mother on one study_date. CL_manual is one value per exam
(see get_CL in utils/preprocessing_utils.py).
"""
import sys
import textwrap
from pathlib import Path

import numpy as np
import polars as pl

FOLDER = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
SPLITS = ['train', 'test']
EXAM = ['CPR_MOTHER', 'study_date']      # one exam = one mother on one day
TARGET = 'CL_manual'                     # manual CL in mm
IMG = 'no_ocr_preprocessed_file_path'    # one image file per row
N_SAMPLE = 300                           # number of image files to open as a test


# ---------- small helpers (numpy only) ----------

def small(n):
    """Counts from 1 to 4 are shown as '<5', so no single person can be seen."""
    n = int(n or 0)
    return '<5' if 0 < n < 5 else str(n)


def spread(values, digits=1):
    """Mean, SD and percentiles of a list of numbers, as one line of text."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 20:
        return f"n={small(len(v))} (too few values to show)"
    d = digits
    text = f"n={len(v)}  mean={v.mean():.{d}f}  sd={v.std():.{d}f}  |"
    # with fewer than 200 values only the quartiles are shown
    percentiles = [1, 5, 25, 50, 75, 95, 99] if len(v) >= 200 else [25, 50, 75]
    for p, q in zip(percentiles, np.percentile(v, percentiles)):
        text += f"  {'median' if p == 50 else str(p) + '%'}={q:.{d}f}"
    return text


def histogram(values, edges, unit='mm'):
    """Prints how many values fall in each range."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    counts, _ = np.histogram(v, bins=edges)
    rows = [(f"below {edges[0]:g}", int((v < edges[0]).sum()))]
    rows += [(f"{a:g} to {b:g}", int(c)) for a, b, c in zip(edges[:-1], edges[1:], counts)]
    rows.append((f"above {edges[-1]:g}", int((v > edges[-1]).sum())))
    biggest = max(max(c for _, c in rows), 1)
    for label, c in rows:
        bar = '' if c < 5 else '#' * int(round(40 * c / biggest))
        print(f"    {label:>9} {unit}: {small(c):>7}  {bar}")


def section(title, fn):
    """Runs one part of the check. An error in one part does not stop the others."""
    try:
        fn()
    except Exception as err:
        print(f"  {title}: could not be computed ({type(err).__name__}: {str(err)[:200]})")


# ---------- tables (polars) ----------

def exam_table(df):
    """One row per exam: number of images, the CL label and the GA at the scan."""
    aggs = [pl.len().alias('n_rows'),
            pl.col(IMG).n_unique().alias('n_img'),
            pl.col(TARGET).max().alias('cl'),
            pl.col(TARGET).n_unique().alias('n_cl')]
    if 'GA_at_scan' in df.columns:
        aggs.append(pl.col('GA_at_scan').median().alias('ga_days'))
    if 'CL' in df.columns:
        # CL from the segmentation (0 = no value): mean over the images that have one
        aggs.append(pl.col('CL').filter(pl.col('CL') > 0).mean().alias('cl_seg'))
    return df.group_by(EXAM).agg(aggs)


def first_value(series):
    """physical_delta_x/y are stored as a list with one number per image."""
    return series.list.first() if isinstance(series.dtype, pl.List) else series


def next_exam(lab):
    """For each mother: days and CL difference between one exam with a CL and her next one."""
    s = lab.sort(EXAM)
    same = (s['CPR_MOTHER'] == s['CPR_MOTHER'].shift(1)).fill_null(False).to_numpy()
    days = (s['study_date'] - s['study_date'].shift(1)).dt.total_days().to_numpy().astype(float)
    diff = np.abs(s['cl'].to_numpy().astype(float) - s['cl'].shift(1).to_numpy().astype(float))
    return days[same], diff[same]


# ---------- the report ----------

def report_split(split, df, exams, lab):
    print(f"\n=== {split}.parquet ===")
    print(f"  image rows: {df.height}   different image files: {df[IMG].n_unique()}   columns: {df.width}")
    print(f"  mothers: {df['CPR_MOTHER'].n_unique()}   children: {df['CPR_CHILD'].n_unique()}   exams: {exams.height}")
    t = df[TARGET]
    print(f"  {TARGET} on image rows: type {t.dtype}, missing (null): {t.null_count()}, "
          f"equal to 0: {small((t == 0).sum())}, above 0: {int((t > 0).sum() or 0)}, below 0: {small((t < 0).sum())}")
    print(f"  exams with a CL: {lab.height} of {exams.height} ({100 * lab.height / max(exams.height, 1):.1f}%)")
    print(f"  mothers with a CL: {lab['CPR_MOTHER'].n_unique()}   images in exams with a CL: {int(lab['n_img'].sum() or 0)}")
    print(f"  exams where the image rows disagree on the CL: {small((exams['n_cl'] > 1).sum())}")
    print(f"  exams with a missing study_date: {small(exams['study_date'].null_count())}")


def check_images(paths):
    try:
        from PIL import Image
    except ImportError:
        print("  image files: Pillow is not installed, so no files were opened (pip install pillow)")
        return
    found, sizes, modes = 0, [], {}
    for p in paths:
        if p is None or not Path(p).is_file():
            continue
        found += 1
        try:
            with Image.open(p) as img:
                sizes.append(img.size)  # (width, height)
                modes[img.mode] = modes.get(img.mode, 0) + 1
        except Exception:
            pass
    print(f"  image files, random sample of {len(paths)}: found {found}, opened {len(sizes)}, colour modes {modes}")
    if sizes:
        width, height = np.array(sizes).T
        print(f"    width in px:  {spread(width, 0)}")
        print(f"    height in px: {spread(height, 0)}")


def main():
    np.seterr(invalid='ignore')  # comparisons with missing values (NaN) are simply False
    print(f"polars {pl.__version__}   folder: {FOLDER}")
    print("This output has only counts and summary numbers (no rows, IDs, dates or file paths).")

    frames, labs, rows = {}, [], []
    for split in SPLITS:
        df = pl.read_parquet(FOLDER / f'{split}.parquet')
        exams = exam_table(df)
        lab = exams.filter(pl.col('cl') > 0)                          # exams with a CL label
        frames[split] = df
        labs.append(lab)
        rows.append(df.join(lab.select(EXAM), on=EXAM, how='semi'))   # image rows of these exams
        section(f"{split}.parquet", lambda: report_split(split, df, exams, lab))

    def cat(column, tables=labs):
        return np.concatenate([t[column].to_numpy().astype(float) for t in tables])

    cl = cat('cl')
    print("\n=== All exams with a CL (train + test) ===")
    print(f"  exams: {len(cl)}   image rows: {sum(r.height for r in rows)}")
    if len(cl) == 0:
        print("  No exam has a CL above 0. Check the column name and how missing values are stored.")
        return

    def cl_numbers():
        print(f"  CL in mm: {spread(cl)}")
        print(f"  share below 25 mm: {100 * (cl < 25).mean():.1f}%   below 15 mm: {100 * (cl < 15).mean():.1f}%")
        print(f"  baseline, always predict the mean CL ({cl.mean():.1f} mm): MAE {np.abs(cl - cl.mean()).mean():.2f} mm")
        print("  CL histogram:")
        histogram(cl, np.arange(0, 85, 5))
    section("CL numbers", cl_numbers)

    def images_per_exam():
        n_img = cat('n_img')
        print(f"  images per exam: {spread(n_img)}")
        print(f"    exams with 1 image: {small((n_img == 1).sum())}   2 to 4: {small(((n_img >= 2) & (n_img <= 4)).sum())}"
              f"   5 to 9: {small(((n_img >= 5) & (n_img <= 9)).sum())}   10 or more: {small((n_img >= 10).sum())}")
        doubles = sum(r.height - r[IMG].n_unique() for r in rows)
        print(f"    image rows that repeat a file (for example twins): {small(doubles)}")
    section("images per exam", images_per_exam)

    def ga_at_scan():
        print(f"  GA at scan in weeks: {spread(cat('ga_days') / 7)}")
    section("GA at scan", ga_at_scan)

    def exams_per_mother():
        n = np.concatenate([t.group_by('CPR_MOTHER').agg(pl.len().alias('n'))['n'].to_numpy() for t in labs])
        print(f"  mothers with a CL: {len(n)}   with 1 exam: {small((n == 1).sum())}   2 exams: {small((n == 2).sum())}"
              f"   3 or more: {small((n >= 3).sum())}")
        pairs = [next_exam(t) for t in labs]
        days = np.concatenate([p[0] for p in pairs])
        diff = np.concatenate([p[1] for p in pairs])
        week, month = days <= 7, days <= 28
        print(f"  next exam of the same mother within 7 days: {small(week.sum())} "
              f"(CL differs in {small((week & (diff > 0)).sum())})   within 28 days: {small(month.sum())}")
        if len(diff) >= 20:
            print(f"    CL change in mm between two exams of the same mother: {spread(diff)}")
    section("exams per mother", exams_per_mother)

    def segmentation_cl():
        if 'cl_seg' not in labs[0].columns:
            print("  CL from the segmentation: there is no column CL")
            return
        seg = cat('cl_seg')
        both = np.isfinite(seg) & (seg > 0)
        if both.sum() < 20:
            print(f"  CL from the segmentation (column CL): exams with a value: {small(both.sum())}")
            return
        d = seg[both] - cl[both]
        print(f"  CL from the segmentation (column CL) against {TARGET}, {int(both.sum())} exams: "
              f"MAE {np.abs(d).mean():.2f} mm, mean difference {d.mean():+.2f} mm, "
              f"correlation {np.corrcoef(seg[both], cl[both])[0, 1]:.2f}")
    section("CL from the segmentation", segmentation_cl)

    def pixel_size():
        for col in ['physical_delta_x', 'physical_delta_y']:
            px = np.concatenate([first_value(r[col]).to_numpy().astype(float) for r in rows]) * 10
            print(f"  {col} x 10 (mm per pixel, if stored in cm): {spread(px, 3)}   missing: {small((~np.isfinite(px)).sum())}")
    section("pixel size", pixel_size)

    def years():
        y = np.concatenate([t['study_date'].dt.year().to_numpy().astype(float) for t in labs])
        values, counts = np.unique(y[np.isfinite(y)], return_counts=True)
        text = ', '.join(f"{int(v)}: {small(c)}" for v, c in zip(values, counts))
        print(textwrap.fill(f"exams with a CL per year: {text}", 110, initial_indent='  ', subsequent_indent='    '))
    section("exams per year", years)

    def devices():
        if 'manufacturer' not in rows[0].columns:
            return
        total = {}
        for r in rows:
            t = r.group_by('manufacturer').agg(pl.len().alias('n'))
            for name, n in zip(t['manufacturer'].to_list(), t['n'].to_list()):
                total[name] = total.get(name, 0) + n
        top = sorted(total.items(), key=lambda item: -item[1])[:8]
        text = ', '.join(f"{name}: {small(n)}" for name, n in top)
        print(textwrap.fill(f"image rows per manufacturer: {text}", 110, initial_indent='  ', subsequent_indent='    '))
    section("devices", devices)

    def image_files():
        paths = []
        for r in rows:
            n = min(N_SAMPLE // len(rows), r.height)
            if n > 0:
                paths += r[IMG].sample(n=n, seed=0).to_list()
        check_images(paths)
    section("image files", image_files)

    def overlap():
        mothers = [set(frames[s]['CPR_MOTHER'].unique().to_list()) for s in SPLITS]
        print(f"  mothers that are in both train and test (should be 0): {small(len(mothers[0] & mothers[1]))}")
    section("train/test overlap", overlap)

    print("\n=== Column names (train.parquet) ===")
    print(textwrap.fill(', '.join(frames['train'].columns), 110, initial_indent='  ', subsequent_indent='  '))


if __name__ == '__main__':
    main()
