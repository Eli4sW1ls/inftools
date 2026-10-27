from typer import Option as Opt
from typing import Annotated as And


def store_txt(
    name: And[str, Opt("-name", help="archive file name, name.h5")] = "archive",
    load: And[str, Opt("-load", help="The path to the folder containing the trajectories")] = "load",
    order: And[bool, Opt("-order", help="Set if order.txt is to be saved")] = False,
    energy: And[bool, Opt("-energy", help="Set if energy.txt is to be saved")] = False,
    traj: And[bool, Opt("-traj", help="Set if traj.txt is to be saved")] = False,
    ):
    """Save/Overwrite text files into a h5 file."""
    import importlib.util
    import os
    import pathlib
    import numpy as np
    if not any([order, energy, traj]):
        print("order, energy and traj are all False, so we will not make h5 file.")
        return

    if importlib.util.find_spec("h5py") is None:
        print("h5py is not installed")
        return
    else:
        import h5py

    filename = pathlib.Path(name).with_suffix('.h5')

    path = pathlib.Path(load)
    types = [
        (order, "order.txt"),
        (energy, "energy.txt"),
        (traj, "traj.txt")
    ]
    dtype_traj = [
        ('time', 'u4'),
        ('trajfile', 'S30'),
        ('index', 'u4'),
        ('vel', 'i1')
    ]

    # path folders load/<pn>; symlinked ones (paths sharing data with an
    # earlier path) are stored as soft links to the group of their target
    path_dirs = sorted((p for p in path.iterdir() if p.name.isdigit()), key=lambda p: int(p.name))
    real_dirs = [p for p in path_dirs if not p.is_symlink()]
    link_dirs = [p for p in path_dirs if p.is_symlink()]
    load_dir = path.resolve()

    def is_soft_link(h5, pn):
        return isinstance(h5.get(pn, getlink=True), h5py.SoftLink)

    def save_file(h5, pn, fname, dtype, ttype):
        arr = np.genfromtxt(
            fname,
            invalid_raise=False,
            encoding="utf-8",
            dtype = dtype,
        )
        if is_soft_link(h5, pn):
            del h5[pn]
        grp = h5.require_group(pn)
        if ttype in grp:
            del grp[ttype]
        grp.create_dataset(
            ttype,
            data=arr,
            compression="gzip",
            chunks=True,
        )

    with h5py.File(filename, "a") as h5:
        for save, ttype in types:
            if not save:
                continue
            dtype = dtype_traj if "traj" in ttype else np.float64
            n_saved = 0
            for pdir in real_dirs:
                if (pdir / ttype).is_file():
                    save_file(h5, pdir.name, pdir / ttype, dtype, ttype)
                    n_saved += 1
            n_linked = 0
            for pdir in link_dirs:
                if not (pdir / ttype).is_file():
                    continue
                target = pdir.resolve()
                existing = h5.get(pdir.name, getlink=True)
                if (target.parent == load_dir and f"{target.name}/{ttype}" in h5
                        and not isinstance(existing, h5py.HardLink)):
                    if existing is not None:
                        del h5[pdir.name]
                    h5[pdir.name] = h5py.SoftLink(f"/{target.name}")
                    n_linked += 1
                else:
                    # target outside load/, not archived, or a copy stored earlier: store a copy
                    save_file(h5, pdir.name, pdir / ttype, dtype, ttype)
                    n_saved += 1
            print(f"saved {n_saved} {ttype} files, {n_linked} symlinked paths as soft links")
