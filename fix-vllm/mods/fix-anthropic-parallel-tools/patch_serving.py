#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
"""Fix parallel tool calls on the Anthropic /v1/messages streaming adapter.

The DeepSeek-V4.1 parser streams every tool-call *name* first and the
*arguments* afterwards (name0,name1,name2,args0,args1,args2). The Anthropic
adapter keeps a single active content block and closes a tool_use block when
the next name arrives, so only the last call's arguments survive; the earlier
calls are emitted with input {} and clients reject them ("missing key at
[\"filePath\"], [\"pattern\"]"). The OpenAI /v1/chat/completions adapter is
index-keyed and is NOT affected.

Fix: buffer tool calls per index and emit each tool_use block (start + full
input_json_delta + stop) once the arguments are known, before message_delta.
Also report stop_reason=tool_use when any tool call was emitted (the DSML stop
string otherwise makes it stop_sequence).
"""
from __future__ import annotations

import sys
from pathlib import Path

DEFAULT = (
    "/usr/local/lib/python3.12/dist-packages/vllm/entrypoints/anthropic/serving.py"
)
MARKER = "ds41-anthropic-parallel-tools"

DECL_OLD = "            tool_index_to_id: dict[int, str] = {}\n"
DECL_NEW = (
    "            tool_index_to_id: dict[int, str] = {}\n"
    "            # ds41-anthropic-parallel-tools: buffered tool calls\n"
    "            buffered_tools: dict = {}\n"
    "            tool_order: list[int] = []\n"
)

FLUSH_ANCHOR = (
    "                events.extend(stop_active_block())\n"
    "                return events\n"
    "\n"
    "            async for item in generator:\n"
)
FLUSH_NEW = (
    "                events.extend(stop_active_block())\n"
    "                return events\n"
    "\n"
    "            def flush_buffered_tools() -> list[str]:\n"
    "                events: list[str] = []\n"
    "                if not buffered_tools:\n"
    "                    return events\n"
    "                for _tc_index in tool_order:\n"
    "                    _tool = buffered_tools.get(_tc_index)\n"
    "                    if not _tool or not _tool[\"name\"]:\n"
    "                        continue\n"
    "                    events.append(\n"
    "                        start_block(\n"
    "                            AnthropicContentBlock(\n"
    "                                type=\"tool_use\",\n"
    "                                id=_tool[\"id\"] or uuid.uuid4().hex,\n"
    "                                name=_tool[\"name\"],\n"
    "                                input={},\n"
    "                            )\n"
    "                        )\n"
    "                    )\n"
    "                    if _tool[\"args\"]:\n"
    "                        _arg_event = AnthropicStreamEvent(\n"
    "                            index=state.block_index,\n"
    "                            type=\"content_block_delta\",\n"
    "                            delta=AnthropicDelta(\n"
    "                                type=\"input_json_delta\",\n"
    "                                partial_json=_tool[\"args\"],\n"
    "                            ),\n"
    "                        )\n"
    "                        events.append(\n"
    "                            wrap_data_with_event(\n"
    "                                _arg_event.model_dump_json(exclude_unset=True),\n"
    "                                \"content_block_delta\",\n"
    "                            )\n"
    "                        )\n"
    "                    events.extend(stop_active_block())\n"
    "                buffered_tools.clear()\n"
    "                tool_order.clear()\n"
    "                return events\n"
    "\n"
    "            async for item in generator:\n"
)

TOOL_COMMENT = (
    "                        # tool calls - process all tool calls in the delta\n"
)
TOOL_END_ANCHOR = (
    "                else:\n"
    "                    error_response = AnthropicStreamEvent(\n"
)
TOOL_NEW = (
    "                        # tool calls: buffer per index (ds41-anthropic-parallel-tools).\n"
    "                        # The parser streams every name before any arguments,\n"
    "                        # so closing a block on the next name would drop args.\n"
    "                        if len(origin_chunk.choices[0].delta.tool_calls) > 0:\n"
    "                            for tool_call in origin_chunk.choices[0].delta.tool_calls:\n"
    "                                _tc_index = (\n"
    "                                    tool_call.index if tool_call.index is not None else 0\n"
    "                                )\n"
    "                                _buf = buffered_tools.get(_tc_index)\n"
    "                                if _buf is None:\n"
    "                                    _buf = {\"id\": None, \"name\": None, \"args\": \"\"}\n"
    "                                    buffered_tools[_tc_index] = _buf\n"
    "                                    tool_order.append(_tc_index)\n"
    "                                if tool_call.id is not None:\n"
    "                                    _buf[\"id\"] = tool_call.id\n"
    "                                    tool_index_to_id[_tc_index] = tool_call.id\n"
    "                                if tool_call.function is not None:\n"
    "                                    if tool_call.function.name:\n"
    "                                        _buf[\"name\"] = tool_call.function.name\n"
    "                                    if tool_call.function.arguments:\n"
    "                                        _buf[\"args\"] += tool_call.function.arguments\n"
    "                            continue\n"
)

USAGE_START = "                            if isinstance(stop_sequence, str):\n"
USAGE_END = (
    "                            chunk = AnthropicStreamEvent(\n"
    "                                type=\"message_delta\",\n"
)
USAGE_NEW = (
    "                            _had_tools = bool(buffered_tools)\n"
    "                            for event in flush_buffered_tools():\n"
    "                                yield event\n"
    "                            if _had_tools:\n"
    "                                stop_delta = AnthropicDelta(\n"
    "                                    stop_reason=\"tool_use\",\n"
    "                                    stop_sequence=None,\n"
    "                                )\n"
    "                            elif isinstance(stop_sequence, str):\n"
    "                                stop_delta = AnthropicDelta(\n"
    "                                    stop_reason=\"stop_sequence\",\n"
    "                                    stop_sequence=stop_sequence,\n"
    "                                )\n"
    "                            else:\n"
    "                                stop_delta = AnthropicDelta(\n"
    "                                    stop_reason=self.stop_reason_map.get(\n"
    "                                        finish_reason or \"stop\"\n"
    "                                    ),\n"
    "                                    # Set explicitly so exclude_unset=True keeps it.\n"
    "                                    stop_sequence=None,\n"
    "                                )\n"
)

DONE_OLD = (
    "                    if data_str == \"[DONE]\":\n"
    "                        for event in stop_and_flush():\n"
)
DONE_NEW = (
    "                    if data_str == \"[DONE]\":\n"
    "                        for event in flush_buffered_tools():\n"
    "                            yield event\n"
    "                        for event in stop_and_flush():\n"
)


def main() -> int:
    path = Path(sys.argv[1] if len(sys.argv) > 1 else DEFAULT)
    text = path.read_text()
    if MARKER in text:
        print("[fix-anthropic-parallel-tools] already patched")
        return 0

    if text.count(DECL_OLD) != 1:
        print("[fix-anthropic-parallel-tools] DECL anchor not unique", file=sys.stderr)
        return 1
    text = text.replace(DECL_OLD, DECL_NEW, 1)

    if text.count(FLUSH_ANCHOR) != 1:
        print("[fix-anthropic-parallel-tools] FLUSH anchor not unique", file=sys.stderr)
        return 1
    text = text.replace(FLUSH_ANCHOR, FLUSH_NEW, 1)

    c_start = text.index(TOOL_COMMENT)
    c_end = text.index(TOOL_END_ANCHOR, c_start)
    text = text[:c_start] + TOOL_NEW + text[c_end:]

    u_start = text.index(USAGE_START)
    u_end = text.index(USAGE_END, u_start)
    text = text[:u_start] + USAGE_NEW + text[u_end:]

    if text.count(DONE_OLD) != 1:
        print("[fix-anthropic-parallel-tools] DONE anchor not unique", file=sys.stderr)
        return 1
    text = text.replace(DONE_OLD, DONE_NEW, 1)

    path.write_text(text)
    print("[fix-anthropic-parallel-tools] patched streaming tool-call assembly")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
