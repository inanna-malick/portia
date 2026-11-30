"""A warm replay must come from bytes that the independent worker actually issued."""
import json
from pathlib import Path
import tempfile
import unittest

from wire import PublicSession, digest
from worker import FIRST_BYTE, restore, store_room, token_for_span


class PublicProjection(unittest.TestCase):
    def test_only_candidate_originated_wire_can_restore_an_ancestor(self):
        request = "<|im_start|>user\nWhat is the approved count?<|im_end|>\n"
        answer = "<|im_start|>user\n<tool_response>\ncount\n-----\n 2\n(1 rows)\n</tool_response><|im_end|>"
        sql = "SELECT COUNT(*) AS count FROM approved;\n</sql>"
        result = "RETURN rows\nSummary: Two approved.\n</result>"
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory)
            vocabulary = archive / "vocabulary"
            vocabulary.mkdir()
            parent = PublicSession()
            parent.prefill(request)
            parent.send("Read", sql.split("\n", 1)[0])
            parent.track_public_span(sql)
            parent.prefill(answer)
            parent.send("Result", result.removesuffix("\n</result>"))
            parent.track_public_span(result)
            store_room(parent, archive)
            cold = PublicSession()
            cold.prefill(request)
            cold.prefill(answer)
            self.assertEqual([], cold.turns)
            self.assertEqual([], cold.history)
            frames = [
                [FIRST_BYTE + b for b in request.encode()],
                [token_for_span(sql, vocabulary)],
                [FIRST_BYTE + b for b in answer.encode()],
                [token_for_span(result, vocabulary)],
            ]
            live = PublicSession()
            restore(live, frames, archive, vocabulary)
            self.assertEqual(2, live.history[0]["turns"][0]["rows"][0][0])
            changed = PublicSession()
            different = [FIRST_BYTE + b for b in answer.replace(" 2", " 1").encode()]
            restore(changed, [*frames[:2], different, frames[3]], archive, vocabulary)
            self.assertEqual([], changed.history)
            snapshot = next(archive.glob("*.json"))
            snapshot.write_text(json.dumps({"forged": True}))
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                restore(PublicSession(), frames, archive, vocabulary)


if __name__ == "__main__":
    unittest.main()
