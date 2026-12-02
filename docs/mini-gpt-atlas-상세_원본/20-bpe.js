// 20-bpe.js — Day 2 byte-level BPE

c('bpe', 'byte-level BPE', 'Day 2 · src/bpe.py · BPETokenizer', {
  s: '자주 붙어 나오는 byte 쌍을 하나의 token으로 합쳐 가며, 문자열을 모델이 받을 수 있는 정수 ID 목록으로 바꾼다.',
  f: 'bpe.py:51',
  d: `모델은 문자열을 직접 받지 못한다. [[tok-emb]]는 정수 ID로 표를 찾아보는 층이라 먼저 텍스트를 ID로 바꿔야 한다.

- 글자 단위: vocabulary가 작지만 문장이 길어진다.
- 단어 단위: 처음 보는 단어가 <unk>가 된다.
- **byte-level BPE**: [[utf8-bytes|byte 256개]]로 시작해 무엇이든 표현하고, 자주 나오는 조각은 [[bpe-train|병합]]해 짧게 만든다.

직접 구현: [[get-pair-counts]], [[merge-pair]], [[bpe-train]]의 while 본문. 나머지([[special-tokens]], [[bpe-encode]], [[bpe-decode]], [[bpe-save-load]])는 제공된다. 교재는 tiktoken을 불러 쓰지만 이 과제는 tiktoken을 쓰지 않는다.`,
});
c('special-tokens', '특수 token', '<pad> <unk> <bos> <eos> · ID 0~3', {
  s: 'ID 0~3에 문장 경계와 빈칸 채우기를 위한 특수 token을 둔다.',
  f: 'bpe.py:15',
  d: `- 0 «<pad>»: 길이를 맞추려 채우는 빈칸. [[padding-right]]와 [[last-nonpad]]에서 다시 만난다.
- 1 «<unk>»: 모르는 것. byte-level이라 실제로는 거의 쓰이지 않는다.
- 2 «<bos>» · 3 «<eos>»: 문장 시작 · 끝. «encode(..., add_bos_eos=True)»일 때 붙는다.

그래서 byte 0~255는 ID 4~259가 되고(BYTE_OFFSET = 4), 첫 merge token은 260이다. 교재의 «<|endoftext|>», «<|unk|>»와 다르다.`,
  code: String.raw`PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN = "<pad>", "<unk>", "<bos>", "<eos>"
SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN]
SPECIAL_IDS = {t: i for i, t in enumerate(SPECIAL_TOKENS)}
BYTE_OFFSET = len(SPECIAL_TOKENS)
NUM_BYTES = 256`,
});
c('utf8-bytes', 'UTF-8 byte 변환', 'str.encode("utf-8") · byte + 4', {
  s: '텍스트를 UTF-8 byte로 바꾸고 각 byte에 4를 더해 기본 token ID로 쓴다.',
  d: `한글 한 글자는 UTF-8에서 보통 **byte 3개**다.

- «"한".encode("utf-8")» → «b'\\xed\\x95\\x9c'»
- «"한글"» → bytes «[237, 149, 156, 234, 184, 128]» → ID «[241, 153, 160, 238, 188, 132]»

한글 · 영문 · 숫자 · 기호 · 이모지가 모두 byte로 표현되므로 처음 보는 단어도 <unk> 없이 처리된다. 대신 한글은 처음에 3배 길어지는데, [[bpe-train]]이 자주 나오는 byte 묶음을 합쳐 다시 줄여 준다.`,
});
c('bpe-train', 'BPE 학습 루프', 'BPETokenizer.train · while 본문 (TODO)', {
  s: '가장 자주 붙어 나오는 pair를 새 token으로 등록하고 병합하기를 목표 vocab 크기까지 반복한다.',
  f: 'bpe.py:77',
  d: `1~3단계(특수 token, byte 256개, 텍스트 → byte ID)는 제공되고, 반복되는 4~6단계를 직접 쓴다.

- 4) [[get-pair-counts]]로 이웃 pair 빈도를 센다.
- 5) 최빈 pair를 고른다. **빈도가 같으면 ID가 작은 pair**를 고른다(docstring의 key 규칙). 새 ID는 현재 vocab 크기(260, 261, …)이고, 새 token의 bytes는 두 token bytes를 이어 붙인 것이다. «id_to_token», «token_to_id», «merges» 세 곳을 모두 갱신한 뒤 [[merge-pair]]로 병합한다.
- 6) 목표 vocab에 닿거나 최빈 빈도가 2 미만이면 멈춘다.

동률 규칙을 지켜야 제공된 vocabulary와 같은 결과가 나온다. [[bpe-encode]]는 «merges»를 학습 순서대로 다시 적용하므로 **merges의 순서가 곧 token ID의 순서**다. 손계산 예는 [[bpe-walkthrough]].`,
  code: String.raw`        self._init_special_tokens()
        ids = [b + BYTE_OFFSET for b in corpus.encode("utf-8")]
        while len(self.id_to_token) < self.vocab_size:
            raise NotImplementedError("BPETokenizer.train의 병합 루프를 구현하세요.")
        return self`,
});
c('get-pair-counts', 'pair 빈도 세기', 'get_pair_counts (TODO)', {
  s: '이웃한 두 token 쌍이 몇 번 나오는지 센다 — 다음에 무엇을 합칠지 정하는 근거.',
  f: 'bpe.py:22',
  d: `torch도 UTF-8도 다루지 않는 순수 함수다. 리스트를 한 칸씩 겹쳐 읽으며 (앞, 뒤) 쌍을 센다.

- «[1, 2, 1, 2, 3]» → «{(1, 2): 2, (2, 1): 1, (2, 3): 1}»
- «[]» → «{}»

[[bpe-train]]이 매 반복마다 이 함수를 다시 부른다. 매번 전체를 다시 세기 때문에 [[scale-basic]]에서 느려진다.`,
});
c('merge-pair', 'pair 병합', 'merge_pair (TODO)', {
  s: 'ids에서 지정한 pair가 나오는 모든 자리를 새 ID 하나로 바꾼 새 리스트를 돌려준다.',
  f: 'bpe.py:35',
  d: `왼쪽부터 훑으며, 맞으면 두 칸을 건너뛴다. **겹쳐서 치환하지 않는다.**

- «merge_pair([1, 2, 1, 2, 3], (1, 2), 99)» → «[99, 99, 3]»
- «merge_pair([5, 5, 5], (5, 5), 99)» → «[99, 5]» (앞의 두 5만 합쳐진다)
- 없는 pair면 그대로

입력 리스트를 제자리에서 고치지 않는다. 학습([[bpe-train]])과 [[bpe-encode]]가 같은 함수를 쓰므로, 여기가 틀리면 두 곳이 함께 틀린다.`,
});
c('bpe-encode', 'encode', 'BPETokenizer.encode · merges 재적용', {
  s: '새 텍스트를 byte ID로 바꾼 뒤, 학습한 merges를 학습 순서 그대로 다시 적용한다.',
  f: 'bpe.py:117',
  d: `k번째 merge의 ID를 260 + k로 계산한다. 그래서 [[bpe-train]]에서 merges 순서와 새 ID 규칙이 어긋나면 encode 결과가 달라진다.

«add_bos_eos=True»이면 앞뒤에 [[special-tokens|<bos>, <eos>]]를 붙인다. 이 결과가 [[dataset]]의 재료다.`,
  code: String.raw`    def encode(self, text: str, add_bos_eos: bool = False) -> list[int]:
        ids = [b + BYTE_OFFSET for b in text.encode("utf-8")]
        for rank, pair in enumerate(self.merges):
            ids = merge_pair(ids, pair, BYTE_OFFSET + NUM_BYTES + rank)
        if add_bos_eos:
            ids = [self.get_bos_id()] + ids + [self.get_eos_id()]
        return ids`,
});
c('bpe-decode', 'decode · round-trip', 'BPETokenizer.decode', {
  s: 'ID를 원래 byte까지 모두 펼쳐 이어 붙인 뒤, 마지막에 한 번만 UTF-8로 해독한다.',
  f: 'bpe.py:125',
  d: `byte를 하나씩 «chr()»로 바꾸면 한글의 중간 byte에서 글자가 깨진다. 그래서 전부 모은 뒤 «bytes(...).decode("utf-8")»를 한 번 부른다.

**round-trip**: «decode(encode(text)) == text»가 늘 성립해야 한다. «"연기, 음악, 연출 모두 좋음 ㅋㅋ"», «"한글 English 123 !?"» 같은 문장으로 확인한다.`,
  code: String.raw`    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        out = bytearray()
        for i in ids:
            if skip_special and i in (0, 1, 2, 3):
                continue
            out += self.id_to_token.get(i, b"")
        return out.decode("utf-8", errors="replace")`,
});
c('bpe-walkthrough', 'merge 순서 손계산', '"aaabdaaabac"', {
  s: '짧은 문자열로 merge가 어떤 순서로 등록되는지 종이에 따라가 본다.',
  d: `byte token: a=101, b=102, c=103, d=104.

- 1) (a, a) 4회 → 260 = "aa"
- 2) (260, a)와 (a, b)가 2회로 동률 → ID가 작은 (a, b) → 261 = "ab"
- 3) (260, 261) 2회 → 262 = "aaab"
- 4) 남은 pair가 모두 1회 → 중단

결과: «encode("aaabdaaabac") = [262, 104, 262, 101, 103]». 2)의 동률 처리가 [[bpe-train]]의 핵심 규칙이다.`,
});
c('bpe-save-load', 'vocabulary 저장 · 불러오기', 'save · load · data/*.json', {
  s: '학습한 vocabulary와 merges를 JSON으로 저장해 규모별로 재사용한다.',
  f: 'bpe.py:102',
  d: `BPE 학습이 막히거나 느리면 제공된 Smoke vocabulary로 Day 3를 진행할 수 있다. 이 경우에도 pair count, 겹치지 않는 병합, merge 순서, round-trip 원리는 설명할 수 있어야 한다.

제공 파일은 [[bpe-train]]과 같은 규칙으로 만들었으므로, 바르게 구현하면 같은 데이터에서 같은 결과가 나온다. [[scale-basic]] vocabulary는 직접 학습해 저장한다.`,
  code: String.raw`tokenizer = BPETokenizer(vocab_size=300)
tokenizer.load("data/nsmc_bpe_vocab_smoke.json")`,
});
