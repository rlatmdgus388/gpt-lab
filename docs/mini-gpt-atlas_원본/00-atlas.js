// 00-atlas.js — mini GPT 과제 한눈에 보기 (교재 장 구성 기반 요약판)
atlas({
  title: 'mini GPT 한눈에',
  kicker: '『밑바닥부터 만들면서 배우는 LLM』 1~6장 흐름 / 큰 그림 → 텍스트 → 어텐션 → GPT → 사전 훈련 → 분류',
  note: '교재 1~6장과 과제 문서 · gpt-lab-v2 src/ 를 바탕으로 요약했다. 교재 문장은 옮기지 않고 풀어 썼으며, 절 번호로 원문 위치를 표시했다. TODO 정답 코드는 넣지 않았다. 세부 내용은 mini-gpt-atlas-상세.html.',
  searchHint: '검색 — 예: 혼잡도, 미래 가리기, 숏컷, 3.5   ( / 키 )',
  files: {},
});

tree(`
mini-gpt :map #256
  ch1 :book #232
    decoder-only =GPT
    llm-what :send
    two-stage :layers
  ch2 =BPE #285
    tokenize-id :hash
    bpe-merge :link
    window :sliders
    embed :grid
  ch3 :eye #25
    why-attention :route
    qkv-idea =QKV
    causal :lock
    weights :scale
    multi-head :people
  ch4 :stack #90
    norm :sliders
    ffn :cpu
    residual :link
    block :box
    gpt-flow :chip
    generate :send
  ch5 :gauge #150
    loss =CE
    sanity :check
    train-loop :loop
    decoding :filter
  ch6 :swap #0
    ft-kinds :flag
    head-swap :key
    last-token :pin
    measure :check
  s-guide :folder #205
    week-plan :clock
    scales :gauge
    rules :shield
`);
