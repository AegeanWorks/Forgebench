"""Gate 0: edit-spec legality, closed-class registry, dose discipline."""
import hashlib
import json
import math
from dataclasses import dataclass, field

CHANNELS = {
    "ffn_down.weight": "down_proj",
    "ffn_up.weight": "up_proj",
    "ffn_gate.weight": "gate_proj",
    "attn_output.weight": "o_proj",
}

# Classes proven exhausted/negative in past projects (Anvil ADR-185/190/194/
# 197/199). Re-screening needs allow_closed set to a recorded new hypothesis.
CLOSED_CLASSES = {
    "smollm2-135m:single-neuron-ffn-attenuation",
    "smollm2-135m:single-neuron-ffn-amplification",
    "smollm2-135m:multi-unit-ffn-stack",
}

POWERS_OF_TWO = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)


class SpecError(ValueError):
    pass


def channel_for(tensor):
    for suffix, channel in CHANNELS.items():
        if tensor.endswith(suffix):
            return channel
    return "down_proj"


@dataclass
class EditSpec:
    name: str
    kind: str  # gguf-patch | experts | lora | none
    model_id: str = ""
    tensor: str = ""
    channel: str = ""
    rows: tuple = ()
    dose: float = 1.0
    quant: str = "Q8_0"
    adapter_path: str = ""
    allow_closed: str = ""
    meta: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data):
        known = set(cls.__dataclass_fields__)
        values = {k: v for k, v in data.items() if k in known}
        values["rows"] = tuple(values.get("rows", ()))
        return cls(**values)

    def to_dict(self):
        out = dict(self.__dict__)
        out["rows"] = list(self.rows)
        return out

    def spec_hash(self):
        blob = json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:16]

    def class_key(self):
        method = self.meta.get("method", "")
        suffix = ":" + method if method else ""
        tag = "-ffn" if "ffn" in self.tensor else ""
        if self.kind == "gguf-patch" and ("single" in self.meta.get("granularity", "")):
            tag = "-single-neuron-ffn" if tag else tag
        return self.model_id.lower() + ":" + self.kind + tag + suffix

    def closed_key(self):
        direction = ""
        if self.dose < 1:
            direction = "-attenuation"
        elif self.dose > 1:
            direction = "-amplification"
        multi = "-stack" in self.meta.get("granularity", "")
        base = self.model_id.lower() + ":"
        if multi:
            return base + "multi-unit-ffn-stack"
        return base + "single-neuron-ffn" + direction


def validate_gate0(spec):
    """Raise SpecError on any Gate-0 violation; return the spec if clean."""
    if spec.kind not in ("gguf-patch", "experts", "lora", "none"):
        raise SpecError("unknown edit kind: " + str(spec.kind))
    if spec.kind == "gguf-patch":
        if not spec.tensor:
            raise SpecError("gguf-patch needs a tensor name")
        want = channel_for(spec.tensor)
        if spec.channel and spec.channel != want:
            raise SpecError("channel mismatch: " + spec.tensor + " wants " + want)
        if len(spec.rows) > 16:
            raise SpecError("spec caps at 16 indices; compose chains explicitly")
        if len(set(spec.rows)) != len(spec.rows):
            raise SpecError("duplicate rows in spec")
        if any((not isinstance(r, int)) or r < 0 for r in spec.rows):
            raise SpecError("rows must be non-negative ints")
        if spec.quant == "Q8_0" and not any(
                math.isclose(spec.dose, p) for p in POWERS_OF_TWO):
            raise SpecError("Q8_0 dose must be an exact power of two "
                            "(0/0.25/0.5/1/2/4); got " + str(spec.dose))
        if spec.dose != 1.0 and spec.closed_key() in CLOSED_CLASSES:
            if not spec.allow_closed:
                raise SpecError("closed class (proven exhausted): "
                                + spec.closed_key()
                                + "; set allow_closed to a recorded new hypothesis")
    if spec.kind in ("experts", "lora") and not spec.adapter_path:
        raise SpecError(spec.kind + " edit needs adapter_path")
    return spec