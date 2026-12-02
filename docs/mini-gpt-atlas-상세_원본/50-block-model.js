// 50-block-model.js — Day 6 TransformerBlock, Day 7 GPTModel

c('block', 'TransformerBlock', 'Day 6 · src/model.py · pre-LN', {
  s: 'attention으로 token끼리 정보를 섞고, FeedForward로 token마다 변환하며, 정규화와 shortcut으로 깊게 쌓아도 학습되게 만든 한 층.',
  f: 'model.py:66',
  d: `attention만으로는 부족하다.

- attention은 섞기만 할 뿐, 섞은 결과를 비선형으로 가공하지 못한다 → [[feedforward]].
- 층을 쌓을수록 값의 크기가 흔들린다 → [[layernorm]].
- 층이 깊어지면 gradient가 앞층까지 잘 안 닿는다 → [[shortcut]].

직접 구현: [[layernorm|LayerNorm.forward]], [[feedforward|FeedForward의 self.layers]], «TransformerBlock.forward». 생성자와 [[gelu]]는 제공된다. 교재 4.2~4.5와 같다. 입력과 출력 shape가 (B, T, C)로 같아서 [[trf-blocks|여러 개를 그대로 이어 쌓을 수 있다]].`,
  code: String.raw`# 과제 문서 7.6절의 데이터 흐름
shortcut = x
x = drop_shortcut(att(norm1(x)))
x = x + shortcut
shortcut = x
x = drop_shortcut(ff(norm2(x)))
x = x + shortcut`,
});
c('pre-ln', 'pre-LN 순서', 'norm → sublayer → dropout → + shortcut', {
  s: '정규화를 각 경로 안쪽 맨 앞에 두고, shortcut 길에는 아무것도 거치지 않은 x를 그대로 둔다.',
  d: `두 경로가 같은 모양이다.

- attention 경로: norm1 → att → drop_shortcut → 입력을 더함
- FFN 경로: norm2 → ff → drop_shortcut → 입력을 더함

shortcut 길이 정규화를 거치지 않으므로 입력에서 출력까지 막힘없는 길이 남는다. 원래 Transformer 논문은 더한 뒤 정규화(post-LN)했지만, GPT-2 이후로는 pre-LN이 깊은 모델에서 더 안정적으로 학습된다.`,
});
c('layernorm', 'LayerNorm', 'LayerNorm.forward (TODO) · scale · shift', {
  s: 'token 벡터 하나의 feature들을 평균 0 · 분산 1로 맞춘 뒤, 학습 가능한 scale · shift를 적용한다.',
  f: 'model.py:22',
  d: `**batch 방향이 아니라 마지막 차원(feature)**을 정규화한다. 그래서 batch 크기나 다른 token과 무관하게 token마다 따로 계산된다.

- 식: «out = scale * (x - mean) / sqrt(var + eps) + shift»
- 분산은 편향 분산(unbiased=False)을 써서 nn.LayerNorm과 수치를 맞춘다.
- eps = 1e-5는 0으로 나누는 것을 막는다.

«return x»로 두면 shape 테스트는 통과하지만 평균 · 표준편차 테스트에서 잡힌다. 블록마다 두 개(norm1, norm2), 모델 끝에 하나([[final-norm]])가 있다.`,
  code: String.raw`class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))`,
});
c('feedforward', 'FeedForward', 'FeedForward.__init__ self.layers (TODO)', {
  s: '각 token 벡터를 따로 4배로 넓혀 비선형 변환한 뒤 원래 크기로 줄인다.',
  f: 'model.py:51',
  d: `구성: «Linear(emb_dim, 4 * emb_dim) → GELU → Linear(4 * emb_dim, emb_dim)», nn.Sequential로 정의한다.

attention이 token **사이**에서 정보를 옮긴다면, FFN은 token **하나 안**에서 그 정보를 가공한다. 넓은 중간 공간에서 더 많은 특징을 표현할 수 있다.

[[gelu]]를 빼면 두 Linear가 곱해져 하나의 선형 변환이 되어 버린다 — 비선형성 테스트가 이것을 잡는다.`,
});
c('gelu', 'GELU', 'tanh 근사 · 교재 4.3 (제공)', {
  s: 'ReLU처럼 음수를 꺾되, 음수 쪽에도 작은 기울기가 남는 매끄러운 활성화 함수.',
  f: 'model.py:43',
  d: `ReLU는 음수 입력에서 기울기가 정확히 0이라 그 뉴런이 학습에서 빠질 수 있다. GELU는 0 근처에서 매끄럽고 음수에도 작은 값이 남는다.

수식을 옮겨 적는 부담을 덜려고 제공된다. [[feedforward]]의 가운데에 넣는다.`,
  code: String.raw`class GELU(nn.Module):
    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(
            torch.sqrt(torch.tensor(2.0 / torch.pi)) * (x + 0.044715 * torch.pow(x, 3))))`,
});
c('drop-shortcut', 'drop_shortcut', 'nn.Dropout(drop_rate)', {
  s: '경로(attention · FFN)의 출력을 shortcut에 더하기 직전에 dropout한다.',
  f: 'model.py:76',
  d: `두 경로가 같은 dropout 모듈을 쓴다. shortcut 쪽 x에는 적용하지 않는다. «model.eval()»에서는 꺼진다.`,
});
c('shortcut', 'shortcut (residual)', 'x = x + shortcut', {
  s: '경로에 들어가기 직전의 x를 보관했다가 출력에 더해, 정보와 gradient가 곧장 지나가는 길을 만든다.',
  d: `더하기의 gradient는 1이라, 경로 안의 gradient가 아무리 작아져도 shortcut 길로는 그대로 앞층에 전달된다. 교재 4.4의 실험처럼 shortcut이 없으면 깊은 층에서 앞쪽 층의 gradient가 거의 0이 된다(vanishing gradient).

또 각 경로는 "입력 전체"가 아니라 "입력에 더할 변화량"만 배우면 된다. shortcut을 빼도 shape 테스트는 통과하지만 residual 테스트에서 잡힌다.`,
});

// ── Day 7 GPTModel ──
c('gpt-model', 'GPTModel', 'Day 7 · GPTModel.forward', {
  s: 'token ID (B, T)를 받아 위치마다 vocabulary 전체에 대한 점수 logits (B, T, V)를 낸다.',
  f: 'model.py:91',
  d: `흐름: in_idx (B, T) → [[embedding|tok_emb + pos_emb]] → [[drop-emb|drop_emb]] → [[trf-blocks]] → [[final-norm]] → [[out-head]] → [[logits]] (B, T, V).

forward는 logits만 반환하고, loss는 [[calc-loss]]가 계산한다(교재와 같은 구조). 속성 이름(tok_emb, pos_emb, drop_emb, trf_blocks, final_norm, out_head)은 finetune.py와 테스트가 그대로 쓰므로 바꾸지 않는다.

직접 구현: «GPTModel.forward»와 [[generation|generate_text_simple]]. 생성자는 제공된다.`,
  code: String.raw`class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])
        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)`,
});
c('trf-blocks', 'Transformer 블록 쌓기', 'nn.Sequential · n_layers', {
  s: 'TransformerBlock n_layers개를 차례로 통과시켜 문맥 표현을 점점 정교하게 만든다.',
  f: 'model.py:97',
  d: `블록의 입력 · 출력 shape가 (B, T, C)로 같기 때문에 nn.Sequential로 그냥 이어 쌓을 수 있다. Smoke · Light는 2층, Basic은 4층이다. 블록마다 parameter는 따로다.

[[finetune]]에서는 이 중 **마지막 블록만** 다시 학습 가능하게 한다 — [[unfreeze-last]].`,
});
c('final-norm', 'final_norm', '마지막 LayerNorm', {
  s: '마지막 블록 출력을 한 번 더 정규화해 out_head에 넣기 좋은 크기로 맞춘다.',
  f: 'model.py:99',
  d: `pre-LN 구조에서는 블록 안 정규화가 경로 앞에만 있어서, 마지막 블록의 출력(shortcut 합)은 정규화되지 않은 채 나온다. 그래서 끝에 하나를 더 둔다. 구현은 [[layernorm]]과 같은 클래스다.

[[unfreeze-last|분류 미세 튜닝]]에서도 학습 대상이다.`,
});
c('out-head', 'out_head', 'Linear(emb_dim, vocab_size, bias=False)', {
  s: '위치마다 C차원 벡터를 vocab_size개 점수로 바꾼다 — "다음 token이 각 후보일 점수".',
  f: 'model.py:100',
  d: `사전 학습에서는 V개 점수를, [[head-swap|분류에서는 2개 점수]]를 내도록 바꿔 끼운다. 몸통(backbone)은 그대로 두고 머리만 바꾸는 것이 전이 학습의 핵심이다.

선택 심화의 weight tying은 이 행렬과 [[tok-emb]]를 같은 parameter로 묶는 것이다 — parameter 수가 크게 준다.`,
});
c('logits', 'logits', '(B, T, V) · softmax 전 점수', {
  s: '확률이 아니라 softmax 전의 날 점수 — 위치 t의 행은 "t+1번째 token" 예측이다.',
  d: `음수도 되고 합이 1도 아니다. 확률이 필요하면 softmax를 거치지만, [[calc-loss|F.cross_entropy]]는 내부에서 log-softmax를 하므로 **logits를 그대로 넘긴다**.

[[generation]]은 마지막 위치 «logits[:, -1, :]»만 쓰고, [[finetune]]은 마지막 non-pad 위치만 쓴다.`,
});
c('model-config', '모델 설정 dict', 'vocab_size · context_length · emb_dim · n_heads · n_layers', {
  s: '모든 층의 크기를 정하는 dict 하나 — 규모별로 SMOKE · LIGHT · BASIC_CONFIG가 제공된다.',
  f: 'configs.py:11',
  d: `- vocab_size: [[tok-emb]] 행 수 · [[out-head]] 출력 수. 토크나이저와 같아야 한다 — [[vocab-match]].
- context_length: [[pos-emb]] 행 수 · mask 크기.
- emb_dim(C), n_heads(H): head_dim D = C / H.
- n_layers, drop_rate, qkv_bias.

모든 팀이 같은 baseline에서 시작하도록 고정되어 있다. 크기를 키우기 전에 Unit · Smoke 검증부터 끝낸다.`,
});
c('shape-trace', 'shape 추적', 'utils.shape_trace · selfcheck --trace', {
  s: '(B, T) 입력이 (B, T, V) logits가 되기까지 각 단계의 shape를 출력해 계산 흐름을 검증한다.',
  f: 'utils.py:32',
  d: `«python tools/selfcheck.py --day 7 --trace»로 실행한다. 단계마다 기대 shape와 대조하면 어디서 축이 어긋났는지 바로 보인다.

다만 shape가 맞아도 값이 틀릴 수 있다 — [[view-pitfall]]이 대표 예다. shape는 오류를 찾는 도구이지 정답의 증거가 아니다.`,
});
