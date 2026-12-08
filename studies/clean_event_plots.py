"""
Delete the per-event plots/ folders (sgd_images.png, sgd_evolution.gif, ...) from study
runs to free disk space. Data files and summary/ plots are left alone, so --plot_only
still works afterwards.

    python studies/clean_event_plots.py                          # everything under studies/results
    python studies/clean_event_plots.py studies/results/val128_default other_run/
    python studies/clean_event_plots.py --dry_run                # list and size only
    python studies/clean_event_plots.py --yes                    # skip the confirmation prompt
"""
import argparse
import os
import re
import shutil

from protoninfer.paths import load_paths, resolve_path

EVENT_DIR = re.compile(r'event_\d+$')
SKIP_DIRS = {'data_files', 'summary'}   # never hold per-event plots; don't walk into them


def find_event_plot_dirs(root):
    """Every <...>/event_NNN/plots directory below root."""
    found = []
    for dirpath, dirnames, _ in os.walk(root):
        if EVENT_DIR.search(dirpath) and 'plots' in dirnames:
            found.append(os.path.join(dirpath, 'plots'))
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and d != 'plots']
    return found


def dir_size(path):
    total = 0
    for dirpath, _, filenames in os.walk(path):
        for f in filenames:
            try:
                total += os.path.getsize(os.path.join(dirpath, f))
            except OSError:
                pass
    return total


def human(n):
    for unit in ('B', 'KB', 'MB', 'GB'):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('roots', nargs='*',
                        help='Run directories, or folders of runs (default: output_dir from configs/paths.yaml)')
    parser.add_argument('--dry_run', action='store_true', help='Report what would be deleted, delete nothing')
    parser.add_argument('--yes', '-y', action='store_true', help='Delete without asking')
    args = parser.parse_args()

    roots = args.roots or [resolve_path(load_paths()['output_dir'])]

    per_run = {}   # run dir -> [(plots dir, bytes)]
    for root in roots:
        if not os.path.isdir(root):
            print(f"Not a directory, skipping: {root}")
            continue
        print(f"Scanning {os.path.abspath(root)} ...")
        for plots_dir in find_event_plot_dirs(root):
            run_dir = plots_dir.split(os.sep + 'events' + os.sep)[0]
            per_run.setdefault(run_dir, []).append((plots_dir, dir_size(plots_dir)))

    if not per_run:
        print("No per-event plot folders found.")
        return

    total = 0
    for run_dir, entries in sorted(per_run.items()):
        size = sum(s for _, s in entries)
        total += size
        print(f"  {human(size):>10}  {len(entries):5d} events  {run_dir}")
    n_dirs = sum(len(e) for e in per_run.values())
    print(f"Total: {human(total)} in {n_dirs} event plot folders across {len(per_run)} runs")

    if args.dry_run:
        return
    if not args.yes and input("Delete them? [y/N] ").strip().lower() != 'y':
        print("Nothing deleted.")
        return

    for entries in per_run.values():
        for plots_dir, _ in entries:
            shutil.rmtree(plots_dir, ignore_errors=True)
    print(f"Deleted {n_dirs} folders, freed about {human(total)}.")


if __name__ == '__main__':
    main()
