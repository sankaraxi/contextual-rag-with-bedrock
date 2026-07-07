# bedrock.py
import os
import json
import boto3
from src import config

client = boto3.client("bedrock-runtime", region_name=config.AWS_REGION)

def invoke_claude(prompt, system=None, max_tokens=1024):
    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    if system:
        body["system"] = system

    response = client.invoke_model(
        modelId=config.CLAUDE_MODEL_ID,
        body=json.dumps(body),
    )
    payload = json.loads(response["body"].read())
    return "".join(b["text"] for b in payload["content"] if b["type"] == "text")


def embed_text(text):
    body = {
        "inputText": text,
        "dimensions": config.TITAN_EMBED_DIMENSIONS,
        "normalize": True,
    }
    response = client.invoke_model(
        modelId=config.TITAN_EMBED_MODEL_ID,
        body=json.dumps(body),
    )
    payload = json.loads(response["body"].read())
    return payload["embedding"]


# isolation test
# print(invoke_claude("Say hi in 5 words"))
# print(len(embed_text("hello world")))  # should print 1024