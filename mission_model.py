"""SmolVLM planner with a restricted memory and plan vocabulary."""

import torch
from PIL import Image

import mission as task
import vla_model as vm


class Planner:
    def __init__(self, processor, net):
        self.net = net
        self.tokenizer = processor.tokenizer
        content = [{"type": "image"}, {"type": "text", "text": "ORDER"}]
        template = processor.apply_chat_template(
            [{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False
        )
        data = processor(images=[Image.new("RGB", (320, 320))], text=template, return_tensors="pt")
        self.prefix, self.suffix = self.tokenizer.decode(data.input_ids[0]).split("ORDER")
        words = [self.tokenizer.encode(" " + w, add_special_tokens=False) for w in task.TOKENS]
        if any(len(w) != 1 for w in words):
            raise ValueError("Expected single-token planner vocabulary")
        self.words = torch.tensor([w[0] for w in words], device="cuda")
        self.vocab = net.lm_head.weight[self.words].float().detach()

    def inputs(self, texts):
        encoded = self.tokenizer(
            [self.prefix + t + self.suffix for t in texts],
            padding=True,
            add_special_tokens=False,
            return_tensors="pt",
        )
        return encoded.input_ids.cuda(), encoded.attention_mask.cuda()

    def logits(self, features, ids, mask):
        h = self.net.model(
            image_hidden_states=features, input_ids=ids, attention_mask=mask, use_cache=False
        ).last_hidden_state
        return h.float() @ self.vocab.T

    @torch.inference_mode()
    def predict(self, features, texts):
        """Autoregressive decoding. Only the vocabulary changes after three memory tokens."""
        ids, mask = self.inputs(texts)
        results = [[] for _ in texts]
        n = len(task.MEMORY)
        rows = torch.arange(len(ids), device=ids.device)
        lengths = mask.sum(1)
        for i in range(8):
            logits = self.logits(features, ids, mask)[rows, lengths - 1]
            tokens = logits[:, :n].argmax(1) if i < 3 else n + logits[:, n:].argmax(1)
            for result, index in zip(results, tokens.tolist(), strict=True):
                if not result or result[-1] not in ("stop", "end"):
                    result.append(task.TOKENS[index])
            if all(r[-1] in ("stop", "end") for r in results):
                break
            ids = torch.nn.functional.pad(ids, (0, 1), value=self.tokenizer.pad_token_id)
            mask = torch.nn.functional.pad(mask, (0, 1))
            ids[rows, lengths] = self.words[tokens]
            mask[rows, lengths] = 1
            lengths += 1
        return [("".join(r[:3]), tuple(r[3:])) for r in results]


class Inference:
    def __init__(self, frames, images):
        processor, net = vm.load(adapter=str(task.OUT / "planner"))
        self.model = Planner(processor, net)
        features = vm.encode(processor, net, images[frames])
        self.vision = dict(zip(frames, features, strict=True))
        self.cache = {}

    def fill(self, requests):
        pending = list(dict.fromkeys(q for q in requests if q not in self.cache))
        for i in range(0, len(pending), 24):
            batch = pending[i : i + 24]
            features = torch.stack([self.vision[f] for f, _ in batch])
            decisions = self.model.predict(features, [t for _, t in batch])
            self.cache.update(zip(batch, decisions, strict=True))

    def __call__(self, frame, text):
        key = (frame, text)
        self.fill([key])
        return self.cache[key]
