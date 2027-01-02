"""Bedrock Converse without AWS: the real boto3 client, answered before anything is sent."""

import json
from urllib.parse import unquote

from botocore.awsrequest import AWSResponse

from .titan import Raw

# https://docs.aws.amazon.com/bedrock/latest/userguide/structured-output.html
UNSUPPORTED = {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"}
UNSUPPORTED |= {"minLength", "maxLength", "maxItems", "uniqueItems", "oneOf"}


def refusal(schema: dict) -> str | None:
    """Why Bedrock would answer 400 to this response schema. Recursive ones are not checked."""
    counts = {"optional": 0, "union": 0}

    def check(node: dict) -> str | None:
        if found := UNSUPPORTED & node.keys():
            return f"unsupported: {found}"
        if node.get("minItems", 0) > 1:
            return "minItems above 1"
        fields = node.get("properties", {})
        if node.get("type") == "object" and node.get("additionalProperties") is not False:
            return "additionalProperties must be false"
        counts["optional"] += len(fields.keys() - set(node.get("required", ())))
        counts["union"] += "anyOf" in node or isinstance(node.get("type"), list)
        below = [*fields.values(), *node.get("$defs", {}).values()]
        below += [*node.get("anyOf", ()), *node.get("allOf", ())]
        below += [node["items"]] if "items" in node else []
        return next(filter(None, map(check, below)), None)

    if reason := check(schema):
        return reason
    return "too complex" if counts["optional"] > 12 or counts["union"] > 16 else None


def text(value: object) -> list[dict]:
    """An answer as Haiku 5.5 sends it: it thinks by default, so the thinking comes first."""
    value = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    thinking = {"reasoningContent": {"reasoningText": {"text": "생각", "signature": "s1"}}}
    return [thinking, {"text": value}]


def call_tool(name: str, args: dict) -> list[dict]:
    return [*text("")[:1], {"toolUse": {"toolUseId": "call-1", "name": name, "input": args}}]


class Converse:
    """reply(body) gives the content blocks to answer with, or an HTTP status to fail with."""

    def __init__(self, reply):
        self.reply, self.urls, self.sent = reply, [], []
        self.error_headers = {}

    def attach(self, client):
        client.meta.events.register("before-send.bedrock-runtime", self.answer)
        return client

    def answer(self, request, **_):
        body = json.loads(request.body)
        self.urls.append(unquote(request.url))
        self.sent.append(body)
        status, headers = 200, {"Content-Type": "application/json"}
        reply = self.reply(body)
        if output := body.get("outputConfig"):
            schema = json.loads(output["textFormat"]["structure"]["jsonSchema"]["schema"])
            reply = 400 if refusal(schema) else reply
        if isinstance(reply, int):
            status = reply
            names = {400: "ValidationException", 403: "AccessDeniedException"}
            headers["x-amzn-ErrorType"] = names.get(status, "ThrottlingException")
            headers |= self.error_headers
            answer = {"message": f"refused {request.body}"}
        else:
            stop = "tool_use" if "toolUse" in reply[-1] else "end_turn"
            answer = {
                "output": {"message": {"role": "assistant", "content": reply}},
                "stopReason": stop,
                "usage": {"inputTokens": 7, "outputTokens": 3, "totalTokens": 10},
                "metrics": {"latencyMs": 1},
            }
        return AWSResponse(request.url, status, headers, Raw(json.dumps(answer).encode()))
