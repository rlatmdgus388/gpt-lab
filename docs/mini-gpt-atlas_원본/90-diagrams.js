// 90-diagrams.js — 구성도 배치 (교재 장 흐름)

dia('mini-gpt', {
  rows: [
    'ch1     ch2  ch3  ch4',
    's-guide .    ch6  ch5',
  ],
  edges: [
    'ch1 -> ch2 : 준비',
    'ch2 -> ch3 : 벡터',
    'ch3 -> ch4 : 부품',
    'ch4 -> ch5 : GPT 모델',
    'ch5 -> ch6 : 사전 훈련된 몸통',
  ],
  steps: [
    '[[ch1]]: LLM은 다음 단어를 맞히도록 훈련된 디코더 모델이다.',
    '[[ch2]]: 텍스트를 BPE로 token ID로 바꾸고, 슬라이딩 윈도로 (입력, 타깃)을 만든다.',
    '[[ch3]]: 각 token이 앞쪽 token을 얼마나 참고할지 정해 문맥을 섞는다.',
    '[[ch4]]: 정규화 · 피드 포워드 · 숏컷을 붙인 블록을 쌓아 GPT를 완성한다.',
    '[[ch5]]: 크로스 엔트로피 손실을 줄이도록 훈련하고 글을 생성해 본다.',
    '[[ch6]]: 출력 층만 바꿔 리뷰의 긍정 · 부정을 분류한다.',
  ],
  legend: { flow: '교재 · 과제 진행 순서' },
});

dia('ch1', {
  rows: ['decoder-only llm-what two-stage'],
  edges: ['decoder-only -> llm-what : 구조', 'llm-what -> two-stage : 대량 학습'],
});

dia('ch2', {
  rows: ['tokenize-id bpe-merge window embed'],
  edges: [
    'tokenize-id -> bpe-merge : 모르는 단어',
    'bpe-merge -> window : token ID',
    'window -> embed : (입력, 타깃)',
  ],
});

dia('ch3', {
  rows: [
    'why-attention qkv-idea causal weights',
    '.             .        .      multi-head',
  ],
  edges: [
    'why-attention ..> qkv-idea : 해결책',
    'qkv-idea -> causal : 점수표',
    'causal -> weights : 미래 = -∞',
    'weights ~> multi-head : 여러 벌',
  ],
});

dia('ch4', {
  rows: [
    'norm ffn      residual',
    '.    block    .',
    '.    gpt-flow generate',
  ],
  edges: [
    'norm ~> block : 앞에 !vh',
    'ffn ~> block',
    'residual ~> block : 더하기 !vh',
    'block -> gpt-flow : n개 쌓기',
    'gpt-flow -> generate : 로짓',
  ],
});

dia('ch5', {
  rows: [
    'loss   train-loop decoding',
    'sanity .          .',
  ],
  edges: [
    'loss -> train-loop : 줄이기',
    'train-loop ~> decoding : 생성할 때',
    'loss ~> sanity : 먼저 확인',
  ],
});

dia('ch6', {
  rows: ['ft-kinds head-swap last-token measure'],
  edges: [
    'ft-kinds -> head-swap : 분류 선택',
    'head-swap -> last-token : (B, T, 2)',
    'last-token -> measure : (B, 2)',
  ],
});

dia('s-guide', {
  rows: ['week-plan scales rules'],
  edges: ['week-plan ..> scales : 매일 작게', 'scales ..> rules : 그리고'],
});
