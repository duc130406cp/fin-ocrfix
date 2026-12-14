"""Kiểm tra các file v1 đã khóa không bị sửa (SHA-256 sau khi chuẩn hóa CRLF thành LF)."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

BUILD_SCRIPT = "src/build_dataset.py"
BUILD_SCRIPT_SHA256 = "b09d0cb82d304e39c3dadfadc8302a81ce601c93d8bcc038758eb9bb1ef6031c"

FROZEN_INPUTS = {
    "data/en_dev.jsonl": "fe1ceb279060fb44e93a6905657ce7c87b34d0d7ca8f80dd0234ce4d7ce1094f",
    "data/en_test.jsonl": "3b0fa3fe5c9a8f9e5e37072b3d3edf1025eb3f771ce030ea2b8a7428e4e2c4ff",
    "data/samples/week1_day1_2/en_dev.jsonl": "0152736cdd49c1f0dca6a8b117d5f50a0c979b69413736f522e196d5caf78cca",
    "data/samples/week1_day1_2/en_test.jsonl": "499036a27613c485c4a3db9edf3264d3d29965f5bd708f85d40948c3bcc32484",
    "data/samples/week1_day1_2/vi_dev.jsonl": "fb0db627aeb220bc9c3ff29bf1acaeee402dde8279669bf154e28df09f05b1ab",
    "data/samples/week1_day1_2/vi_test.jsonl": "33cc160f3b2037dc637c5b97d3fa2cb6acd90780e781e4d23f8ac7afa4f1d20a",
    "data/vi_dev.jsonl": "e2b7cabe6bdcdb064893986b79cdb3b31bef88f1e4160a0922e80fe7c999a318",
    "data/vi_test.jsonl": "4938d5898eaa4b81480b73dbca9aa8c582a84f2fd107dcd92548bfff87661010",
    "prompts/en_basic.txt": "6636eced0a1d382d02395210db5c84a696f2585771f188e6c4967fba9c5489a7",
    "prompts/en_strict.txt": "6f9b9c09bdad3181706e53d3fb986bf13dfb8e7d7279f5247cbae5ad73239d18",
    "prompts/vi_basic.txt": "d86e58696a226ec2a514caaa4a63b3f29226302970dabd81f74042303dfa9f5c",
    "prompts/vi_strict.txt": "39a60ad414a295d76995853fe9cf1148f80b3576e831aff661ffb3742cb310e8",
    "results/predictions/baseline_en_heavy.jsonl": "9f7650081682e4d41910695bedc64cff274e7f9db78b7fd74fb0e5de37c91a09",
    "results/predictions/baseline_en_light.jsonl": "caf63802e90fe6601378ece385c805984333f2cd331c5b10e6f9c10d3f07c1dc",
    "results/predictions/baseline_vi_heavy.jsonl": "a2db1946db2f2b29221b1b2a07555130382ff8c1bf2d498196e22278e0353396",
    "results/predictions/baseline_vi_light.jsonl": "700f75e6797510ee1721aff8a48fc48b8feb7fd47492eb56bf4f99f92c47b643",
    "results/predictions/coedit-large_en_heavy.jsonl": "74f875867b067da287a43b9ee861a57224e236fac7c29a5a0175e87db19047d4",
    "results/predictions/coedit-large_en_light.jsonl": "911961856c92d1cf0a5adbca75808e4670d4af4b50fc931cf1d9e535882e2684",
    "results/predictions/qwen3.5-2b-basic_en_heavy.jsonl": "8f56652586b7d8140509e3b5bd9d5725bf5212201235bbe8d32c30b5683c062f",
    "results/predictions/qwen3.5-2b-basic_en_light.jsonl": "0bd01be49f54249d354649efaf6a2922213f135e23c29dcad939241c81210dab",
    "results/predictions/qwen3.5-2b-basic_vi_heavy.jsonl": "abae18e39868794e1909d632f487add5a4ca6404407aff916784ba0455fdf456",
    "results/predictions/qwen3.5-2b-basic_vi_light.jsonl": "c444d2cabf77555871e1bdfa970a605e89508cb28cac71cb015226102486cb8c",
    "results/predictions/qwen3.5-2b-strict_en_heavy.jsonl": "fe7da58defd62944f149ac7dc08acf1a1b17e0bb3b9723f03ea1c4649e1b48d4",
    "results/predictions/qwen3.5-2b-strict_en_light.jsonl": "7b97a4a72fb964022f79bd5c6af406e2bf37363d09f645d29a65a86b210c3b56",
    "results/predictions/qwen3.5-2b-strict_vi_heavy.jsonl": "bbc9fc13847da326ca1883b703cee7c3bcaded4c4924d330581fe092569abaac",
    "results/predictions/qwen3.5-2b-strict_vi_light.jsonl": "403476b74f79ef20081bd2e36b6cb1682530e6c01c24bab3eadc4c41bab4ab47",
    "results/predictions/vietnamese-correction-v2_vi_heavy.jsonl": "3b978e994783d68df63a062f7efe72bc3c105de6dc344a294dae357dba2c8f02",
    "results/predictions/vietnamese-correction-v2_vi_light.jsonl": "28df8ebc3032a0758110742b4ac565e66c54d072775ff59200a4b2cde464dacc",
    "results/predictions/vn-spell-correction-small_vi_heavy.jsonl": "44183839f6926b0717c7fa31f7532f235d36e00bdb543e0e0adcbcc38fc2d172",
    "results/predictions/vn-spell-correction-small_vi_light.jsonl": "da61657442378729eb9379f269d154c98990d440d43eda140357ef8c92df69ed",
    "results/summary.csv": "05a383b9aa9feb72b82590a5f26854ab07aa9cc7b7c11f2aebe5545b80cd05c2",
}

POSTQA_FILES = {
    "data/en_test.jsonl": "3b0fa3fe5c9a8f9e5e37072b3d3edf1025eb3f771ce030ea2b8a7428e4e2c4ff",
    "data/vi_test.jsonl": "4938d5898eaa4b81480b73dbca9aa8c582a84f2fd107dcd92548bfff87661010",
    "data/en_dev.jsonl": "fe1ceb279060fb44e93a6905657ce7c87b34d0d7ca8f80dd0234ce4d7ce1094f",
    "data/vi_dev.jsonl": "e2b7cabe6bdcdb064893986b79cdb3b31bef88f1e4160a0922e80fe7c999a318",
    "data/qa/adjudication.csv": "ee15f8b2b8aeda4d241480c4d29182b43a6e5bbdd7adb271ef1da485660a610a",
    "data/qa/qa_summary.json": "4e94f8c3b5e7dfeb25297773020a676c124b738c7834087355b6b6f9c5281aa8",
    "data/terms.csv": "7fc71bd72349b74b2e2eb710519e7ed2e38b21a8d679086e693f123342aa0c23",
    "data/sources.csv": "99dcde919998136f8f373fc10398c8d425fb1b20765484b0d539b453574aa2b6",
}

LOCKED_DATA = {
    "data/dataset.meta.json": "64f7a883154ef9ed99b5372e76a9f5863b7219409131be921771ba95b73affcc",
    "data/line_manifest.jsonl": "93d87c4a440fd79af6ef599f8b2068b2fa68e67081cfea71e65364b753bb1502",
    "data/validation.json": "d42e5a88dbb78877f6524d656f8cbe4784d7d573cabcb7cb5d3616e9af08f61d",
    "data/integration.json": "dcf831823ca1a9a1439d39b22715c9dba030eafc3cdb2d0168fc3ad88e50122d",
}

V1_ARTIFACTS = {
    "data/dataset.lock.json": "37a6be9f4390abfbd5c511d63579c4cff4ab53578b5595dcc01934739e07c8c2",
    "data/dataset.postqa.json": "ceaa35aa82e99ca427425c3636f52b86b3c149f27e9db6b4dca22075c7bbb36d",
    "results/validation/frozen_inputs.json": "990d2935f8d1d04577930240bbcd567de4d868fbd7a7ec81b406a1ef8fa46f21",
    "src/metrics.py": "898558d2d68e85114b69aff08ae28fc05b8ac12d3106665bff7e7901902f11ce",
    "src/correction_policy.py": "584998cc14b86998f0fefa0c11bfd5fc24c90d76b494f455405b08f5d80845ed",
    "data/qa/README.md": "602b891a104c49e1fe237d68b4452ad1b0c3e2188f2e64123f2788807966e575",
    "data/qa/qa_master_100.csv": "3ba0ce6ba26af032f725afda8a535c1cb2b38b51818321a05c34a83cf9f53f48",
    "data/qa/sheet_R1.csv": "7aeca7484cd526af55b0dc054ff0b5e667bce3af83c2332c78d2a2e77236e4aa",
    "data/qa/sheet_R2.csv": "916f49f4276ee8b726616645d0457789628d2953a91561505cfa484f38f539af",
    "data/qa/sheet_R3.csv": "5656086da0dd08f6a056c7286d8e46050eea710cb5d4340fe4968b369ac2e324",
    "data/qa/sheet_R4.csv": "4e4fad2f3632229ee638bf3d9af2ddc0f358a87228e029bc8f4dadcbbca22342",
    "data/qa/sheet_R5.csv": "d51a048739211785ce653ace7c5887990abd00388cd2224c91fbdeee55bbdcf8",
    "data/qa/viewer.html": "8077ecc073b4cc1dfd1baee06f12f49bebc66be6473fc3dd57f2cfe74006fe8c",
    "data/dataset_stats.json": "69243c3ce9fed29285a429f7ab862005aa4b5f65833fc526ddeab5216c2d19c1",
    "data/samples/week1_day1_2/dataset.meta.json": "e8c9164a2ef97410ac1aceaf89497fd4e4d3629df8cdcf629c82d6e584df2cd9",
    "data/samples/week1_day1_2/line_manifest.jsonl": "99936213c0058824660778b04f084877eab4fc60b73f4aa3ecbf7dcc6a1580c7",
    "data/samples/week1_day1_2/sources.csv": "5613716609e370826924915ab155df00f47e0ef78e5e6f5896e9481583b551fe",
    "results/metrics/baseline_en_heavy.json": "63cb7777e1b40995b8e1e4901fbeb3bb7988cf4b8b77ec9a4bc0cdb022bad148",
    "results/metrics/baseline_en_light.json": "4bc04e1a083c8a908164d4f92a2f4b446fc39052b5244d2a3f5ed4ad462409ab",
    "results/metrics/baseline_vi_heavy.json": "fe103e9b0234ede5e7e27e6e92b7d734e5d6a1f103caeb56aa09bfed97184ac3",
    "results/metrics/baseline_vi_light.json": "214610fae07a2170baa0d3874f102f5e310879cb21a9f87443c284acf0976584",
    "results/metrics/coedit-large_en_heavy.json": "507599953fe2a1bb3483a7d160ec3c53d44b4386e8dc4846ede0fd8524bb0a73",
    "results/metrics/coedit-large_en_light.json": "4757f94d5d34262a670293b325ed014296405c25e32ace4bec0f9de1acaae1f1",
    "results/metrics/qwen3.5-2b-basic_en_heavy.json": "0c63cea17c53fd2803bbc79a96ebdef1976da831931a6ce9bfcbe79b154f8bdd",
    "results/metrics/qwen3.5-2b-basic_en_light.json": "2d45dfe8f5db3a88e4a3c6473a6bc865a557e4f32126a176fe257be57a5bbeae",
    "results/metrics/qwen3.5-2b-basic_vi_heavy.json": "d2589dcd0e4cfb8c69489f43c6ddb4e1bd71aa1770fccb1d7b8395f6bf2e712f",
    "results/metrics/qwen3.5-2b-basic_vi_light.json": "ae0b2c618682f0250eb6583ced57434c15bc3ed7789a0789f7282536d01d13cb",
    "results/metrics/qwen3.5-2b-strict_en_heavy.json": "0fddff475ec059771d2e2b40d1b030dc4b1795d64f0d7c28ea8f6772b384cb0e",
    "results/metrics/qwen3.5-2b-strict_en_light.json": "0534037279d41755588c38564b3b485425c3d864f111b5e5fc17482ef271718b",
    "results/metrics/qwen3.5-2b-strict_vi_heavy.json": "9d55fdf7c43ae29614caf450c65cf11ab4c7cbfeecd38668e946359c78b44b35",
    "results/metrics/qwen3.5-2b-strict_vi_light.json": "44603917f88a12c801f919548edc6fe063415bc2af731e7c3adca758c8ba163b",
    "results/metrics/vietnamese-correction-v2_vi_heavy.json": "7f1ed6487d26e3d699d9bd861931aa9aecb80b3f30018babf6b3c27b2934507c",
    "results/metrics/vietnamese-correction-v2_vi_light.json": "c6f5746872d8ae6c283bf07ed047ed777bc3b51920222d8386ede87ac7a743e0",
    "results/metrics/vn-spell-correction-small_vi_heavy.json": "5b6c3cfe7d9511db508d60e35530ac4db03d471ca661b302225011b14515332c",
    "results/metrics/vn-spell-correction-small_vi_light.json": "27435a6f44027eaf3fa930543f6be6dfc604c2b41fe1141298f53e27ee1b58ce",
    "results/logs/baseline_en_heavy.meta.json": "f5976c32b6136a6360d4619f40e92214abf807520f967ad7ce8f7d034f5b7d1c",
    "results/logs/baseline_en_light.meta.json": "490732d93c063b789b769d4cf686208a777b0a9f82a32a9b8ef0ba6032de1252",
    "results/logs/baseline_vi_heavy.meta.json": "da072e363fb49da694ae7fc52998621b946b9e97f7cd29efd1744d56ff511120",
    "results/logs/baseline_vi_light.meta.json": "a17baf3905b01d5fbbca94ea9bed86e6db833130db5282a1049e536814ec1f9a",
    "results/logs/coedit-large_en_heavy.meta.json": "1e2b169c6596262fb45f4d57e1c8e897d259a00040b122e7c0aec09b856a6221",
    "results/logs/coedit-large_en_light.meta.json": "e7c90af46fbea8fc9e9b63860f59e8a9d5c26ef9fcc01bd0a76386126f7f2445",
    "results/logs/qwen3.5-2b-basic_en_heavy.meta.json": "af78a27038bfabfa5cd47480291c9da2660a6c132b995f51941b1e11ccad96d2",
    "results/logs/qwen3.5-2b-basic_en_light.meta.json": "fc1fb89b43c6d6929cbbf01098ae6967793a1b2acac1db5b28b0c54cef117dc6",
    "results/logs/qwen3.5-2b-basic_vi_heavy.meta.json": "b6873a5d00c8509da6fe644f34552b55b9072992dbc88f5b4f3e8c93eb2a50e8",
    "results/logs/qwen3.5-2b-basic_vi_light.meta.json": "9a68f68b58967d4e2e92336500e92840536f8d6dec49dcd28c138e49d98f0e66",
    "results/logs/qwen3.5-2b-strict_en_heavy.meta.json": "6fa4fe8d7d03c1cd3440d7e86ffa7b1281815ae330e5959c4f4a210d6aa18f31",
    "results/logs/qwen3.5-2b-strict_en_light.meta.json": "52e6bc19f8b322c0a47a039757e49ce5b0dccf0e2e2a02195adf91764ba66aff",
    "results/logs/qwen3.5-2b-strict_vi_heavy.meta.json": "8fa1b34254c9a3916bae6436ad92b6b9917a7571722c81e9c486a6d17171c9e2",
    "results/logs/qwen3.5-2b-strict_vi_light.meta.json": "32e740a7c948cbbb05390b531655a82858210ec19159b7952db683858ca5c9c5",
    "results/logs/vietnamese-correction-v2_vi_heavy.meta.json": "3094533951cac72a9970cc76e1f23fa98415ab912808c140c1cae780cbcd3b06",
    "results/logs/vietnamese-correction-v2_vi_light.meta.json": "a5d989092a5e7c9e79455bdfc8227adb274bdcd17ab619fd3977304a364bbd4d",
    "results/logs/vn-spell-correction-small_vi_heavy.meta.json": "5efcfdfbd3962ed10dcecb776f0144a1346d769c2dee920f8c013545c68efeec",
    "results/logs/vn-spell-correction-small_vi_light.meta.json": "284bd7c468d3492d30aedd95a3bc017dc2e20ce6641c6519aaa78a188c329de4",
}


def sha256_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_json(relpath: str) -> dict:
    return json.loads((ROOT / relpath).read_text(encoding="utf-8"))


class TestFrozenInputs(unittest.TestCase):
    def assert_hashes(self, table: dict[str, str]) -> None:
        for relpath, expected in table.items():
            with self.subTest(path=relpath):
                path = ROOT / relpath
                self.assertTrue(path.is_file(), f"thiếu file đã khóa: {relpath}")
                self.assertEqual(sha256_lf(path), expected, f"file đã khóa bị sửa: {relpath}")

    def test_frozen_inputs(self) -> None:
        self.assertEqual(len(FROZEN_INPUTS), 31)
        self.assert_hashes(FROZEN_INPUTS)

    def test_postqa_files(self) -> None:
        self.assertEqual(len(POSTQA_FILES), 8)
        self.assert_hashes(POSTQA_FILES)

    def test_locked_data(self) -> None:
        self.assert_hashes(LOCKED_DATA)

    def test_v1_artifacts(self) -> None:
        self.assert_hashes(V1_ARTIFACTS)

    def test_build_script(self) -> None:
        self.assertEqual(load_json("data/dataset.lock.json")["build_script_sha256"],
                         BUILD_SCRIPT_SHA256)
        self.assertEqual(sha256_lf(ROOT / BUILD_SCRIPT), BUILD_SCRIPT_SHA256)

    def test_tables_match_manifests(self) -> None:
        frozen = load_json("results/validation/frozen_inputs.json")
        self.assertTrue(frozen["all_unchanged"])
        self.assertEqual({f["path"]: f["sha256_lf"] for f in frozen["files"]}, FROZEN_INPUTS)
        self.assertEqual(load_json("data/dataset.postqa.json")["files_sha256_lf"], POSTQA_FILES)
        lock_files = load_json("data/dataset.lock.json")["files"]
        for relpath, expected in LOCKED_DATA.items():
            self.assertEqual(lock_files[Path(relpath).name], expected)
        self.assertEqual(lock_files["sources.csv"], POSTQA_FILES["data/sources.csv"])

    def test_no_new_files_in_v1_locations(self) -> None:
        # Một runner v2 còn để thư mục mặc định của v1 sẽ thêm file mới chứ không sửa file cũ.
        known = {*FROZEN_INPUTS, *POSTQA_FILES, *LOCKED_DATA, *V1_ARTIFACTS}
        patterns = (
            "data/*.jsonl",
            "data/dataset.*",
            "data/qa/*",
            "results/predictions/*",
            "results/metrics/*",
            "results/logs/*",
        )
        for pattern in patterns:
            with self.subTest(pattern=pattern):
                found = {p.relative_to(ROOT).as_posix() for p in ROOT.glob(pattern)}
                self.assertEqual(sorted(found - known), [])

    def test_crlf_normalised(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            crlf, lf = Path(tmp) / "crlf.txt", Path(tmp) / "lf.txt"
            crlf.write_bytes(b"a\r\nb\r\n")
            lf.write_bytes(b"a\nb\n")
            self.assertEqual(sha256_lf(crlf), sha256_lf(lf))


if __name__ == "__main__":
    unittest.main()
