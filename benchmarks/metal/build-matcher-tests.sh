#!/bin/bash
# Host-side tests and the real Qwen vocabulary oracle, without a CUDA build.
set -euo pipefail
here=$(cd "$(dirname "$0")/../.." && pwd)
out=${1:?usage: build-matcher-tests.sh BUILD_DIRECTORY [CONTROL_CPP]}
mkdir -p "$out"
out=$(cd "$out" && pwd)
control=${2:-}
if [[ -n "$control" && "$control" != /* ]]; then control="$PWD/$control"; fi
cd "$here"

compile() {
    clang++ -std=c++20 -O3 -DUTF8PROC_STATIC -Iinclude -Isrc -Ithird_party \
        -Ithird_party/{llama-jinja,cpp-httplib,spdlog/include} "$@"
}

clang -O3 -DUTF8PROC_STATIC -c third_party/utf8proc/utf8proc.c -o "$out/utf8proc.o"
objects=("$out/utf8proc.o")
for source in tests/test_structured_output.cpp \
    src/text/{unicode,tokenizer,jinja,output_session,prompt_layout,tool_call_parser}.cpp \
    src/text/{chat_template,prompt_lookup,image_processor,frontend}.cpp \
    third_party/llama-jinja/jinja/{json,lexer,parser,runtime,string,value,unicode}.cpp \
    src/serve/{request_validation,openai_common,openai_chat_request}.cpp; do
    obj="$out/${source//\//_}.o"
    compile -c "$source" -o "$obj"
    objects+=("$obj")
done

compile src/text/structured_output.cpp "${objects[@]}" -o "$out/test-matcher"
if [[ -n "$control" ]]; then
    compile "$control" "${objects[@]}" -o "$out/control"
fi
