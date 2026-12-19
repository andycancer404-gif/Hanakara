"""Pure-Python core bug-fix regression tests (runnable without PySide6)."""
from __future__ import annotations

import gzip
import json
import queue
import sys
import tempfile
import unittest
from array import array
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import (  # noqa: E402
    alignment, assfile, audio, fa_kara, lyric_search, mili, online,
    pipeline, preview, projects, reading, render, separate, settings,
    singers, styles, template_library, timing,
)


class CorePureBugFixTests(unittest.TestCase):
    def test_pipeline_mixed_lang_detects_single_simplified_char(self) -> None:
        res = pipeline.validate_lyrics("あいうえお这")
        codes = {issue["code"] for issue in res["issues"]}
        self.assertIn("mixed_lang", codes)

    def test_projects_delete_rejects_traversal_and_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "projects"
            root.mkdir()
            sentinel = Path(tmp) / "keep.txt"
            sentinel.write_text("ok", encoding="utf-8")
            with mock.patch.object(projects, "PROJECTS", root):
                for bad in ("", ".", "..", "../keep", "a/b"):
                    with self.assertRaises(ValueError):
                        projects.delete(bad)
                self.assertTrue(sentinel.is_file())

    def test_projects_load_non_dict_and_list_null_updated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "projects"
            pdir = root / "p1"
            pdir.mkdir(parents=True)
            (pdir / "project.json").write_text("[]", encoding="utf-8")
            p2 = root / "p2"
            p2.mkdir()
            (p2 / "project.json").write_text(
                json.dumps({"id": "p2", "meta": {"title": "T"}, "updated": None}),
                encoding="utf-8",
            )
            with mock.patch.object(projects, "PROJECTS", root):
                self.assertIsNone(projects.load("p1"))
                listed = projects.list_projects()
                self.assertEqual([x["id"] for x in listed], ["p2"])
                self.assertEqual(listed[0]["updated"], 0)

    def test_projects_load_backfills_missing_lyrics_raw(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "projects"
            pdir = root / "legacy"
            pdir.mkdir(parents=True)
            (pdir / "project.json").write_text(json.dumps({
                "id": "legacy", "meta": {"title": "T"},
                "lyrics": {"pages": [{"name": "主词", "original": "[00:03.00]薄紅"}]},
                "artifacts": {}, "stages": {},
            }), encoding="utf-8")
            with mock.patch.object(projects, "PROJECTS", root):
                loaded = projects.load("legacy")
                self.assertEqual(loaded["lyrics"]["raw"], "[00:03.00]薄紅")
                self.assertIn("sub", loaded["stages"])

    def test_projects_copy_media_failed_does_not_mutate_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "projects"
            src = Path(tmp) / "video.mp4"
            src.write_bytes(b"abc123")
            with mock.patch.object(projects, "PROJECTS", root):
                p = {"id": "p1", "source": {}}
                with self.assertRaises(RuntimeError):
                    projects.copy_media(
                        p, src, progress=lambda *_a: (_ for _ in ()).throw(RuntimeError("abort")))
                self.assertEqual(p["source"], {})

    def test_settings_migrates_legacy_track_bindings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "settings.json"
            cfg.write_text(json.dumps({
                "track_bindings": {
                    "主词": {"styles": ["CustomA", "CustomB"], "mode": "dual"},
                    "副歌": {"styles": ["Harmony"], "mode": "single"},
                },
            }), encoding="utf-8")
            with mock.patch.object(settings, "SETTINGS_PATH", cfg):
                loaded = settings.load()
                groups = settings.load_style_groups(loaded)
                self.assertEqual(groups["主词"]["styles"], ["CustomA", "CustomB"])
                self.assertEqual(groups["副歌"]["styles"], ["Harmony"])

    def test_timing_interleave_small_extend_and_section_sep(self) -> None:
        lines = [
            {"start": 1000, "end": 2000, "text": "{\\k50}A", "actor": ""},
            {"start": 2200, "end": 3000, "text": "{\\k50}B", "actor": ""},
            {"start": 4000, "end": 5000, "text": "{\\k50}C", "actor": ""},
        ]
        rows, _ = timing.interleave(
            lines, ["K1", "K2"], advance=3000, extend=100, sep=1000,
        )
        for row in rows:
            self.assertNotIn("\\k-", row["text"])
            self.assertGreaterEqual(row["end"], row["start"])
        # Section boundary at line 2 must not overlap row 0 on K1
        self.assertGreaterEqual(rows[2]["start"], rows[0]["end"])

    def test_alignment_actor_reset_and_whitespace(self) -> None:
        units = alignment.parse_karaoke_text(r"{\-A}{\k10}a{\-}{\k20}b{\k10\k15}c")
        self.assertIsNotNone(units)
        assert units is not None
        self.assertEqual(units[0].get("actor"), "A")
        self.assertNotIn("actor", units[1])
        self.assertEqual([u["dur"] for u in units], [10, 20, 10, 15])

        line_units = [
            {"base": "a", "furi": "", "dur": 0},
            {"base": " ", "furi": "", "dur": 0},
            {"base": "b", "furi": "", "dur": 0},
        ]
        alignment.apply_verbatim_to_units(line_units, {
            "plain": "ab", "start": 1000, "end": 2000,
            "words": [
                {"text": "a", "start": 1000, "dur": 400},
                {"text": "b", "start": 1400, "dur": 600},
            ],
        })
        self.assertGreater(line_units[0]["dur"], 0)
        self.assertGreater(line_units[-1]["dur"], 0)

    def test_assfile_save_sanitizes_event_and_parses_multi_k(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ev.ass"
            doc = assfile.AssFile()
            doc.events = [assfile.Event(
                layer=0, start=0, end=1000,
                style="K1,x", name="A, B",
                margin_l=0, margin_r=0, margin_v=0,
                effect="e,1", text="hi\nthere", comment=False,
            )]
            assfile.save(doc, path)
            reloaded = assfile.load(path)
            self.assertEqual(len(reloaded.events), 1)
            self.assertEqual(reloaded.events[0].text, r"hi\Nthere")
        syls = assfile.parse_karaoke(r"{\k10\k20}ab")
        self.assertEqual([s["dur"] for s in syls], [10, 20])

    def test_audio_rms_clip_on_int16_min_and_non_dict_meta(self) -> None:
        samples = array("h", [-32768] * 512)
        lv_py = audio._level_python(samples, 256)
        self.assertIsNotNone(lv_py)
        assert lv_py is not None
        self.assertEqual(list(lv_py["rms"]), [32767, 32767])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "projects"
            with mock.patch.object(projects, "PROJECTS", root):
                p = {"id": "p1"}
                _, meta_p = audio.pyramid_paths(p)
                meta_p.write_text("null", encoding="utf-8")
                media = Path(tmp) / "m.wav"
                media.write_bytes(b"123")
                self.assertIsNone(audio.load_pyramid(p, media))

    def test_reading_deconjugate_kanji_follow_and_corrupt_full_dict(self) -> None:
        d = {"走る": "はしる", "言う": "いう"}
        self.assertEqual(reading.annotate_line("走り出す", d), "{走|はし}り出す")
        self.assertEqual(reading.annotate_line("言い方", d), "{言|い}い方")
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "full.json.gz"
            bad.write_bytes(gzip.compress(b'{"entries": {}}')[:10])
            with mock.patch.object(reading, "FULL_PATH", bad):
                reading.clear_cache()
                self.assertIsNone(reading.full_dictionary())

    def test_singers_empty_list_and_7digit_hex_and_alias_import(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "singers.json"
            with mock.patch.object(singers, "SINGERS_PATH", cfg):
                singers.save([])
                self.assertEqual(singers.load(), [])
            proj = {"singers": [], "theme": {"singer": "Ghost", "primary": "&H00FFFFFF&"}}
            self.assertEqual(singers.project_singers(proj), [])
        self.assertEqual(singers._normalize_ass_color("&H1234567&"), "&H01234567&")
        recs, _ = singers.parse_manual_import("Alice | Decade | #112233")
        self.assertEqual(recs[0]["aliases"], ["Decade"])
        self.assertEqual(recs[0]["primary"], "&H00332211&")

    def test_styles_create_library_and_add_or_replace_strip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lib_dir = Path(tmp) / "libs"
            with mock.patch.object(styles, "LIBRARY_DIR", lib_dir), \
                    mock.patch.object(styles, "LEGACY_PATH", Path(tmp) / "missing.json"):
                styles.create_library("Extra", [{"Name": " S1 "}])
                self.assertIn(styles.DEFAULT_NAME, styles.list_libraries())
                styles.add_or_replace({"Name": "  NewS  "})
                styles.add_or_replace({"Name": "NewS"})
                names = [s["Name"] for s in styles.load()]
                self.assertEqual(names.count("NewS"), 1)

    def test_online_feedback_index_and_curly_apostrophe(self) -> None:
        fb = online._feedback({0: {"reason": "err"}}, ["first", "last"])
        self.assertIn("第 1 行原文：first", fb)
        self.assertNotIn("last", fb)
        self.assertTrue(online._is_ascii_word_char("’"))

    def test_lyric_search_ts_rounding_qrc_ass_and_enhanced_lrc(self) -> None:
        self.assertEqual(lyric_search._fmt_lrc_ts(59999), "[01:00.00]")
        qrc_lines = lyric_search.parse_qrc("[ti:Song]\n[1000,1000]あ(1000,500)い(1500,500)")
        self.assertEqual(len(qrc_lines), 1)
        self.assertTrue(lyric_search._QRC_LINE_RE.search("[ti:Song]\n[1000,1000]あ"))
        ass = lyric_search.parse_ass_karaoke_line(
            r"Dialogue: 0,0:00:01.00,0:00:03.00,Default,,0,0,0,,{\k20}{\c&HFFFFFF&}あ{\k30}い"
        )
        self.assertIsNotNone(ass)
        assert ass is not None
        self.assertEqual(ass["plain"], "あい")
        enh = lyric_search.parse_enhanced_lrc_line(
            "[00:10.00]<00:10.00>Hi <00:11.00>there<00:12.00>", next_start=40000,
        )
        self.assertIsNotNone(enh)
        assert enh is not None
        self.assertEqual(enh["words"][-1]["dur"], 1000)

    def test_mili_fill_starts_and_convert_line_gap(self) -> None:
        lines = [
            {"plain": "x" * 50, "start": 0},
            {"plain": "x", "start": None},
            {"plain": "y", "start": 10000},
        ]
        mili._fill_starts(lines)
        self.assertGreater(lines[1]["start"], 8000)

        our_line = {
            "text": "あいう", "plain": "あいう",
            "units": [
                {"base": "あ", "furi": "", "dur": 0},
                {"base": "x", "furi": "", "dur": 0},
                {"base": "い", "furi": "", "dur": 0},
            ],
        }
        mk_units = [
            {"reading": "あ", "start_ms": 1000, "end_ms": 1500},
            {"reading": "い", "start_ms": 2000, "end_ms": 2500},
        ]
        conv = mili._convert_line(our_line, {"start_ms": 1000, "end_ms": 2500}, mk_units)
        self.assertGreater(conv["units"][0]["dur"], 0)
        self.assertGreater(conv["units"][1]["dur"], 0)

    def test_template_library_rejects_path_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lib_dir = Path(tmp) / "tpl"
            lib_dir.mkdir()
            outside = Path(tmp) / "secret.ass"
            outside.write_text("keep", encoding="utf-8")
            idx = lib_dir / "index.json"
            idx.write_text(json.dumps({
                "default": "builtin",
                "items": [{"id": "bad", "name": "Bad", "file": "../secret.ass"}],
            }), encoding="utf-8")
            with mock.patch.object(template_library, "LIBRARY_DIR", lib_dir), \
                    mock.patch.object(template_library, "INDEX", idx):
                self.assertEqual(template_library.items(), [])
                template_library.delete_template("bad")
                self.assertTrue(outside.is_file())

    def test_separate_pump_utf8_split_and_eof_sentinel(self) -> None:
        import io
        payload = '进度 50%\r@@RESULT@@{"ok":true,"msg":"分离完成"}\n'.encode("utf-8")
        # Force 3-byte boundary reads to split multibyte CJK UTF-8 sequences
        raw_stream = io.BytesIO(payload)
        q_out: queue.Queue = queue.Queue()

        class _ChunkedStream:
            def read(self, _n: int) -> bytes:
                return raw_stream.read(3)

        separate._pump(_ChunkedStream(), q_out)
        items = []
        while not q_out.empty():
            items.append(q_out.get_nowait())
        self.assertIs(items[-1], separate._EOF)
        self.assertIn('@@RESULT@@{"ok":true,"msg":"分离完成"}', items)


if __name__ == "__main__":
    unittest.main()
