"""Wire encoding shared by control execution and resource accounting."""

import json


def encode_eager_control(token_count):
    """Match the reviewed AFD compact, sorted JSON schema for one eager stage."""
    if type(token_count) is not int or token_count <= 0:
        raise ValueError("native control token count must be a positive integer")
    payload = {
        "dp_metadata_list": {
            "0": {
                "num_tokens_across_dp_cpu": [token_count],
                "max_tokens_across_dp_cpu": token_count,
            }
        },
        "is_graph_capturing": False,
        "is_warmup": False,
        "is_graph_replaying": False,
        "is_profile": False,
    }
    return json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
