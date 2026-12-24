#!/usr/bin/env python3
# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Proves whole packages without Bazel, with the steps of `bazel/proofs.bzl`.

    prove_packages.py library/core library/std examples/rounding

For each package it runs `interface`, `contracts`, `theorem` and `typing`. The crates below it only get their
interfaces and contracts, unless they are named as well. The last lines say what was proved and what was left out.

It takes packages with one `rattle_library`, and stops at an attribute that it doesn't know. It doesn't prove a
package's tests (`NAME.tests`), which Bazel does, and it links nothing, so it gives no verdict.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import mmap
import os
import posixpath
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

MACOS_DIR = Path(__file__).resolve().parent
RATTLE_DIR = MACOS_DIR.parents[1]
REPO_DIR = RATTLE_DIR.parent
sys.path.insert(0, str(MACOS_DIR))
from prove_macos import ensure_checked_logic  # noqa: E402

# What changes a proof, and what doesn't. Any other attribute is an error, so none is dropped without a word.
USED_ATTRIBUTES = {"name", "const_eval", "deps", "needs_type_depth", "sliced", "unproved", "uses_core"}
IGNORED_ATTRIBUTES = {"large", "tags", "test_deps", "threads", "unproved_tests", "visibility"}


@dataclass(frozen=True)
class Package:
    path: str
    name: str
    root: Path
    deps: tuple[str, ...]
    const_eval: bool
    type_depth: int | None
    sliced: bool
    unproved: tuple[str, ...]

    @property
    def is_library(self) -> bool:
        return self.path == f"library/{self.name}"


def package_path(label: str) -> str:
    """`library/os` for `//library/os`, `//library/os:os` or `library/os/`."""
    path, _, target = label.removeprefix("//").rstrip("/").partition(":")
    if label.startswith((":", "@")) or (target and target != Path(path).name):
        sys.exit(f"{label}: only a package's main crate can be named, as in //library/os")
    # One spelling for each package: `is_library` and the output folders go by it.
    path = posixpath.normpath(path)
    if path.startswith("/") or path.split("/")[0] == "..":
        sys.exit(f"{label}: name a package by its path inside rattle/, as in library/os")
    return path


def read_package(path: str) -> Package:
    folder = RATTLE_DIR / path
    build_file = folder / "BUILD.bazel"
    if not build_file.is_file():
        sys.exit(f"{path}: there is no {build_file}")
    calls = [
        statement.value
        for statement in ast.parse(build_file.read_text(encoding="utf-8")).body
        if isinstance(statement, ast.Expr)
        and isinstance(statement.value, ast.Call)
        and isinstance(statement.value.func, ast.Name)
        and statement.value.func.id == "rattle_library"
    ]
    if len(calls) != 1:
        sys.exit(f"{path}: expected one rattle_library in its BUILD.bazel, but found {len(calls)}")

    given = {keyword.arg: keyword.value for keyword in calls[0].keywords}
    unknown = sorted(str(name) for name in given.keys() - USED_ATTRIBUTES - IGNORED_ATTRIBUTES)
    if calls[0].args or unknown:
        sys.exit(f"{path}: this script can't prove a package with {', '.join(unknown) or 'unnamed arguments'}")
    attributes = {name: ast.literal_eval(value) for name, value in given.items() if name in USED_ATTRIBUTES}

    name = attributes["name"]
    if name != folder.name:
        sys.exit(f"{path}: its crate is named {name}, not {folder.name}")
    roots = [file for file in (folder / "src/lib.rs", folder / "src/lib.rt") if file.exists()]
    if len(roots) != 1:
        sys.exit(f"{path}: expected either src/lib.rs or src/lib.rt")
    core = ["library/core"] if attributes.get("uses_core", True) else []
    return Package(
        path=path,
        name=name,
        root=roots[0],
        deps=tuple(core + [package_path(label) for label in attributes.get("deps", [])]),
        const_eval=attributes.get("const_eval", False),
        type_depth=attributes.get("needs_type_depth"),
        sliced=attributes.get("sliced", False),
        unproved=tuple(attributes.get("unproved", [])),
    )


def antt_files(package: Package, folder: str) -> list[str]:
    """The options for specs/ or proofs/, named as `antt_name` in proofs.bzl does."""
    top = RATTLE_DIR / package.path

    def below(name: str) -> list[tuple[str, Path]]:
        return [(file.relative_to(top / name).as_posix(), file) for file in sorted((top / name).rglob("*.antt"))]

    named = below(folder)
    if folder == "specs":
        named += [(f"Lemmas/{name}", file) for name, file in below("lemmas")]
        # The proofs that give the impls' members are part of the contracts.
        named += [
            (f"../proofs/{name}", file)
            for name, file in below("proofs")
            if name == "Impls.antt" or name.startswith("Impls/")
        ]
    return [word for name, file in named for word in ("--antt", f"{name}={file}")]


class Prover:
    def __init__(self, rattle: Path, work: Path, logic_cache: Path, threads: int) -> None:
        self.rattle, self.work, self.threads = rattle, work, threads
        self.packages: dict[str, Package] = {}
        self.with_contracts: dict[str, bool] = {}
        self.written: list[Path] = []
        hashes, checked, libraries = ensure_checked_logic(rattle, logic_cache, threads)
        self.logic = ["--checked-logic", str(checked), "--logic-hashes", str(hashes)]
        self.logic += [word for name, folder in libraries for word in ("--logic", f"{name}={folder}")]

    def package(self, path: str) -> Package:
        if path not in self.packages:
            package = self.packages[path] = read_package(path)
            for dep in package.deps if package.sliced else ():
                if not self.package(dep).sliced:
                    sys.exit(f"{path}: a sliced crate can't depend on {dep}, which isn't sliced")
        return self.packages[path]

    def below(self, package: Package) -> list[Package]:
        """All the crates below it, each after its own dependencies."""
        found: dict[str, Package] = {}

        def visit(path: str) -> None:
            if path not in found:
                for dep in self.package(path).deps:
                    visit(dep)
                found[path] = self.package(path)

        for dep in package.deps:
            visit(dep)
        return list(found.values())

    def output(self, package: Package, extension: str) -> Path:
        return self.work / package.path / f"{package.name}.{extension}"

    def forget(self, package: Package) -> None:
        """Removes an earlier run's outputs, so that none is left to pass for one of this run."""
        for extension in ("rti", "rtc", "contracts", "untyped", "theorem"):
            self.output(package, extension).unlink(missing_ok=True)

    def run(self, step: str, package: Package, extension: str, words: list[str]) -> bool:
        output = self.output(package, extension)
        output.parent.mkdir(parents=True, exist_ok=True)
        # antt trusts the cache beside a step's output.
        shutil.rmtree(output.with_name(output.name + ".cache"), ignore_errors=True)

        command = [str(self.rattle), step, "--crate-name", package.name, "--threads", str(self.threads)]
        started = time.monotonic()
        process = subprocess.Popen(command + ["--output", str(output)] + words, cwd=RATTLE_DIR)
        _, status, usage = os.wait4(process.pid, 0)
        process.returncode = os.waitstatus_to_exitcode(status)

        # macOS counts in bytes, and Linux in KiB.
        gigabytes = usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024) / 1e9
        passed = process.returncode == 0 and output.is_file()
        result = "passed" if passed else f"FAILED (exit code {process.returncode})"
        seconds = time.monotonic() - started
        print(f"{step:10} {package.path:20} {result:7} {seconds:6.1f} s {gigabytes:5.1f} GB", flush=True)
        if passed and extension in ("contracts", "untyped", "theorem"):
            self.written.append(output)
        return passed

    def inputs(self, package: Package) -> list[str]:
        """What both `contracts` and `theorem` read of the crates below, and the depth of both."""
        direct = [self.package(path) for path in package.deps]
        words = [word for it in direct for word in ("--interface", str(self.output(it, "rti")))]
        if package.const_eval:
            words += [word for it in direct for word in ("--codegen-interface", str(self.output(it, "rtc")))]
        # No crate passes the standard library's contracts on.
        library = [it for it in self.below(package) if it.is_library]
        read = library + [it for it in direct if not it.is_library]
        words += [word for it in read for word in ("--contracts", str(self.output(it, "contracts")))]
        return words + (["--max-type-depth", str(package.type_depth)] if package.type_depth is not None else [])

    def state(self, package: Package) -> bool:
        """Checks the crate's contracts, after those of the crates below it."""
        if package.path not in self.with_contracts:
            self.with_contracts[package.path] = all(self.state(self.package(dep)) for dep in package.deps)
            self.with_contracts[package.path] = self.with_contracts[package.path] and self.state_alone(package)
        return self.with_contracts[package.path]

    def state_alone(self, package: Package) -> bool:
        direct = [self.package(path) for path in package.deps]
        words = ["--library-crates", package.name] if package.is_library else []
        for it in direct:
            words += ["--interface", str(self.output(it, "rti")), "--codegen-interface", str(self.output(it, "rtc"))]
        words += ["--codegen-output", str(self.output(package, "rtc")), str(package.root)]
        if not self.run("interface", package, "rti", words):
            return False

        library = [it.name for it in self.below(package) + [package] if it.is_library]
        words = (["--library-crates", ",".join(library)] if library else []) + self.logic + self.inputs(package)
        words += antt_files(package, "specs") + ["--untracked", str(package.root)]
        return self.run("contracts", package, "contracts", words)

    def prove(self, package: Package) -> bool:
        if not self.state(package):
            return False
        own = (["--library-crates", package.name] if package.is_library else []) + self.logic
        sliced = ["--sliced"] if package.sliced else []
        contracts = ["--contracts", str(self.output(package, "contracts"))]
        words = own + self.inputs(package) + contracts
        words += [word for module in package.unproved for word in ("--unproved-module", module)]
        words += antt_files(package, "proofs") + sliced + ["--then-typing", "--untracked", str(package.root)]
        if not self.run("theorem", package, "untyped", words):
            return False

        words = own + [word for it in self.below(package) for word in ("--contracts", str(self.output(it, "contracts")))]
        return self.run("typing", package, "theorem", words + [str(self.output(package, "untyped"))] + sliced)

    def records(self) -> list[str]:
        """A line for each module that antt wrote, with the hash of all but antt's build id and what follows from it."""
        lines = []
        for path in sorted(self.written):
            label = path.relative_to(self.work).as_posix()
            found = 0
            with open(path, "rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
                for header in re.finditer(rb"--@ antt-checked [^\0]*?--@ body (\d+)\n", data):
                    kept = [
                        line
                        for line in header[0].split(b"\n")
                        if not line.startswith((b"--@ kernel ", b"--@ head ", b"--@ digest ", b"--@ seal "))
                    ]
                    module = re.search(rb"--@ module (.*)", header[0])
                    body = data[header.end() : header.end() + int(header[1])]
                    digest = hashlib.sha256(b"\n".join(kept) + body).hexdigest()
                    lines.append(f"{label} {module[1].decode() if module else '?'} {digest}\n")
                    found += 1
            # A sliced crate's .theorem only says that its types check.
            if not found and path.suffix != ".theorem":
                sys.exit(f"{path}: found no module, so antt's format has changed and --records needs an update")
        return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("packages", nargs="+", metavar="PACKAGE", help="a package below rattle/, as library/std")
    parser.add_argument("--rattle", type=Path, default=REPO_DIR / "build/rattle", help="default: build/rattle")
    parser.add_argument("--logic-cache", type=Path, default=REPO_DIR / "build/logic-cache")
    parser.add_argument("--work", type=Path, default=REPO_DIR / "build/verify/packages", help="where the outputs go")
    parser.add_argument(
        "-j",
        "--threads",
        type=int,
        default=4,
        help="default: 4. More threads take more memory. With 4 on an M5, the theorem steps of core and std peaked "
        "at 5 to 9 GB. In a Linux VM with 8 GB, 4 ran out of memory, and 2 passed with some swap",
    )
    parser.add_argument(
        "--records",
        type=Path,
        metavar="FILE",
        help="write a hash of each module that antt wrote, without its build id, seal and digests. "
        "`diff` two of these to compare machines",
    )
    args = parser.parse_args()

    paths = list(dict.fromkeys(package_path(label) for label in args.packages))
    prover = Prover(args.rattle.resolve(), args.work.resolve(), args.logic_cache.resolve(), args.threads)
    # Reading them all first finds a package that can't be proved before the slow steps start.
    packages = [prover.package(path) for path in paths]
    for package in packages:
        for it in prover.below(package) + [package]:
            prover.forget(it)
    proved = {package.path: prover.prove(package) for package in packages}

    print()
    for package in packages:
        print(f"{'PROVED' if proved[package.path] else 'NOT PROVED'} {package.path}")
        if package.unproved:
            print(f"  left out, as `unproved` in its BUILD.bazel: {', '.join(package.unproved)}")
        assumed = [it.path for it in prover.below(package) if not proved.get(it.path)]
        if assumed:
            print(f"  relies on contracts whose proofs didn't run or pass here: {', '.join(assumed)}")
    if args.records:
        args.records.write_text("".join(prover.records()), encoding="utf-8")
    sys.exit(0 if all(proved.values()) else 1)


if __name__ == "__main__":
    main()
