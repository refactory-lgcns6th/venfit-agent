"""Titan without AWS: the real boto3 client, answered before anything is sent."""

import io
import json
from threading import Lock

from botocore.awsrequest import AWSResponse


class Raw(io.BytesIO):
    def stream(self, **_):
        yield self.read()


class Titan:
    """statuses are answered in order, and the last one repeats."""

    def __init__(self, client, statuses=(200,)):
        self.sent, self.statuses, self.lock = [], list(statuses), Lock()
        client.meta.events.register("before-send.bedrock-runtime", self.answer)

    def answer(self, request, **_):
        with self.lock:
            self.sent.append(request)
            status = self.statuses.pop(0) if self.statuses[1:] else self.statuses[0]
        text = json.loads(request.body)["inputText"]
        answer = {"embedding": [float(len(text))] * 1024, "inputTextTokenCount": 1}
        headers = {"Content-Type": "application/json"}
        if status != 200:
            headers["x-amzn-ErrorType"] = {403: "AccessDeniedException"}.get(
                status, "ThrottlingException"
            )
            answer = {"message": f"refused {text}"}
        return AWSResponse(request.url, status, headers, Raw(json.dumps(answer).encode()))
