"""Gain-wave data builder tests."""
import unittest

from forgebench.train_data import build_calc, build_single, decontaminate, parse_gsm_answer


class TrainDataTests(unittest.TestCase):
    def test_parse_annotations(self):
        segs, tail, final = parse_gsm_answer("She has 20 packs. <<20*2=40>> 40 total. #### 40")
        self.assertEqual(segs[0]["expr"], "20*2")
        self.assertEqual(segs[0]["result"], "40")
        self.assertEqual(final, "40")

    def test_build_single_and_calc(self):
        item = {"prompt": "q?", "answer": "40",
                "raw_answer": "Step. <<20*2=40>> Done. #### 40"}
        single = build_single(item)
        self.assertIn("FINAL: 40", single[-1]["content"])
        calc = build_calc(item)
        roles = [m["role"] for m in calc]
        self.assertEqual(roles, ["system", "user", "assistant", "user", "assistant"])
        self.assertIn("CALC_RESULT: 40", calc[3]["content"])

    def test_decontaminate(self):
        train = [{"id": "t1", "prompt": "Same Question?"}]
        test = [{"id": "s1", "prompt": "same question"}]
        self.assertFalse(decontaminate(train, test)["clean"])

    def test_encode_example_stub_tokenizer(self):
        from forgebench.train_data import encode_example

        class StubTok:
            def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
                text = "".join(m["role"] + ":" + m["content"] + ";" for m in msgs)
                return text + ("assistant:" if add_generation_prompt else "")
            def __call__(self, text):
                return {"input_ids": [ord(c) % 97 for c in text]}

        msgs = [{"role": "user", "content": "q"},
                {"role": "assistant", "content": "a"}]
        enc = encode_example(StubTok(), msgs, max_len=64)
        self.assertIsNotNone(enc)
        ids, labels = enc
        self.assertTrue(all(x == -100 for x in labels[:3]))
        self.assertIsNone(encode_example(StubTok(), msgs, max_len=1))


if __name__ == "__main__":
    unittest.main()