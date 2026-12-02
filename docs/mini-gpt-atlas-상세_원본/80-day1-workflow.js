// 80-day1-workflow.js — Day 1 개념과 진행 규칙

c('day1-llm', 'Day 1 · LLM과 GPT 기본 개념', '교재 1장 · 코드 없음', {
  n: 'Day 1 · LLM 기본 개념',
  s: 'LLM이 무엇을 어떻게 학습하고, GPT가 어떤 구조로 한 token씩 문장을 만드는지 큰 그림을 먼저 잡는다.',
  d: `TODO와 테스트가 없는 날이다. Day 2부터 만들 부품이 전체에서 어떤 역할인지 미리 그려 두고, 개발 환경과 데이터 준비를 마친다(«python tools/selfcheck.py --day 1»).

핵심 연결: [[llm-next-token]]을 [[self-supervised|라벨 없이]] 대량으로 학습한 것이 사전 학습이고, 그 위에 [[pretrain-finetune|미세 튜닝]]을 얹는다. 구조는 [[decoder-only]].`,
});
c('decoder-only', '디코더 전용 GPT', 'decoder-only · BERT vs GPT', {
  s: 'Transformer의 디코더만 쌓아, 앞 token만 보고 다음 token을 만드는 자기 회귀 모델.',
  d: `원래 Transformer는 인코더(입력 이해) + 디코더(출력 생성)다. BERT는 인코더 기반으로 양방향을 보고, GPT는 디코더 기반으로 [[causal-mask|앞쪽만]] 본다.

이 과제의 [[gpt-model]]이 바로 이 구조다. 교재 1.4 · 1.6.`,
});
c('llm-next-token', '다음 token 예측', 'next-token prediction', {
  s: 'LLM의 학습 목표는 단 하나 — 앞의 token들로 다음 token의 확률 분포를 맞히는 것.',
  d: `번역 · 요약 · 질의응답 같은 능력도 이 단순한 목표를 거대한 데이터로 학습한 결과로 나타난다(창발적 능력, 교재 1.6).

과제에서는 [[next-token-shift]]로 데이터를 만들고 [[calc-loss]]로 측정한다.`,
});
c('self-supervised', '자기 지도 학습', 'self-supervised · 라벨 없음', {
  s: '텍스트 자체에서 정답(다음 token)을 만들어 내므로 사람이 라벨을 붙이지 않아도 학습할 수 있다.',
  d: `그래서 웹 규모의 텍스트를 그대로 학습에 쓸 수 있다. GPT-3의 사전 학습 데이터는 수천억 token 규모이고, 그만큼 비용이 크다(교재 1.5).

이 과제는 같은 원리를 NSMC 리뷰 140만 자로 축소해 [[run-scales|단계적으로]] 경험한다.`,
});
c('pretrain-finetune', '사전 학습 → 미세 튜닝', 'pretraining · fine-tuning', {
  s: '라벨 없는 대량 텍스트로 파운데이션 모델을 만들고, 라벨 있는 작은 데이터로 특정 작업에 맞춘다.',
  d: `- 사전 학습: [[training]] — 다음 token 예측
- 미세 튜닝: 지시 따르기 또는 분류. 이 과제는 분류 — [[finetune]]

교재 1.7의 3단계(구현 → 사전 학습 → 미세 튜닝)가 이 과제의 Day 2~7 구현, Day 7~8 사전 학습, Day 8 미세 튜닝과 그대로 대응한다.`,
});
c('day1-resources', '참고 자료', '3Blue1Brown · Karpathy · Transformer Explainer', {
  s: '교재 1장과 함께 그림 · 실험으로 개념을 보충하는 영상과 글.',
  d: `시간이 부족하면 처음 셋과 Transformer Explainer만 본다.

- 3Blue1Brown, Large Language Models explained briefly (약 8분) — 가장 먼저
- 3Blue1Brown, Transformers (Deep Learning Ch.5, 약 27분) — embedding, softmax, temperature
- Andrej Karpathy, Intro to Large Language Models (약 1시간)
- Transformer Explainer — 브라우저에서 GPT-2 small로 다음 token 확률 · attention · temperature 관찰
- Jay Alammar, The Illustrated GPT-2 — Day 4~7 복습에도 좋다

선택: Attention Is All You Need(2017), Language Models are Few-Shot Learners(2020).`,
});

// ── 진행 규칙 ──
c('workflow', '진행 방법 · 규칙', 'branch · PR · 테스트 · REPORT', {
  s: '팀원 모두가 모든 TODO를 각자 branch에서 구현하고, PR 리뷰로 하나를 골라 병합한다.',
  d: `파일별로 한 명씩 나눠 맡으면 전체 흐름을 놓치므로 나누지 않는다.

Day마다: 개념과 작은 입력 확인 → TODO 구현 → [[day-tests]] · [[selfcheck]] → 원리 · 결과 · 불변조건을 설명할 수 있으면 다음 Day로. Day는 순서 이름일 뿐 하루에 하나씩이라는 뜻이 아니다.

막히면 [[hints]], AI는 [[ai-policy]] 범위 안에서. 결과는 [[report]]에 바로 기록한다.`,
});
c('git-branch', 'branch · Pull Request', '개인 branch · main 직접 push 금지', {
  s: '각자 branch에서 작업하고, 서로의 구현을 PR로 리뷰한 뒤 팀이 고른 하나를 병합한다.',
  d: `- main/master에는 직접 push하지 않는다.
- 병합 전에 현재 Day 테스트와 **앞선 Day에서 통과한 테스트**를 함께 확인한다.
- 데이터 파일, checkpoint, token, 비밀번호, 개인 환경 파일은 commit하지 않는다.`,
});
c('day-tests', '현재 Day 테스트 먼저', 'pytest tests/test_*.py -v', {
  s: '처음엔 전체 테스트가 실패하는 게 정상이므로, 지금 Day의 테스트부터 돌린다.',
  d: `- Day 2 «test_bpe.py» · Day 3 «test_dataset.py» · Day 4 «test_attention_practice.py» · Day 5 «test_attention.py»
- Day 6 «pytest tests/test_model.py -v -k "LayerNorm or FeedForward or TransformerBlock"»
- Day 7 «test_model.py», «test_train.py» · Day 8 «test_finetune.py»

«NotImplementedError»가 나오면 현재 Day의 TODO가 남아 있는지 본다. 처음부터 «pytest tests/ -v»만 반복하면 원인 모듈을 찾기 어렵다.`,
});
c('selfcheck', 'selfcheck', 'tools/selfcheck.py --day N · --trace · --all', {
  s: 'Day별 테스트 실행과 개념 자가 점검 질문을 한 번에 돌린다.',
  d: `- «--day 1»: 개념 질문만(코드 없음)
- «--day 7 --trace»: [[shape-trace|shape 추적]]까지 출력
- «--all»: 제출 전 전체 테스트와 개념 질문

실패하면 해당 Day의 핵심 계산과 불변조건부터 다시 확인한다.`,
});
c('report', 'REPORT.md · 제출물', '완성한 src/ · gpt-lab.ipynb · 테스트 결과 · REPORT.md', {
  s: '규모별 설정 · loss 변화 · 생성 예시 · 중단 위치와 이유, 그리고 참고와 AI 사용을 기록한다.',
  d: `제출물: 완성한 src/ 코드, 실행 가능한 gpt-lab.ipynb, 전체 테스트 결과, REPORT.md.

Colab 런타임이 끊기면 결과가 사라지므로 loss와 생성 예시는 나오는 즉시 적는다. 선택 심화는 성능 순위가 아니라 조건 · 관찰 · 한계를 정확히 설명하는 것이 의미다.`,
});
c('hints', 'HINTS.md', '생각할 방향 → 사용할 연산 → 의사 코드', {
  s: 'docstring · 작은 입력 · 테스트 메시지로 시도한 뒤에도 막히면 한 단계씩 연다.',
  d: `TODO의 docstring은 정답이 아니라 입력 · 출력 shape, 지켜야 할 조건, 자주 하는 실수를 알려 준다. 그것으로 먼저 시도한다.

힌트는 세 단계로 나뉘어 있다. 한 단계 열고 다시 시도하고, 사용한 단계를 [[report]]의 "참고와 AI 사용"에 기록한다.`,
});
c('ai-policy', 'AI 사용 원칙', '개념 · API · 오류 해석만', {
  s: 'AI는 개념 이해, PyTorch API 확인, 내 코드의 오류 해석에만 쓰고 TODO 전체 구현은 맡기지 않는다.',
  d: `받은 설명은 작은 tensor나 테스트로 직접 검증하고 [[report]]의 "참고와 AI 사용"에 기록한다. 테스트 정답 코드를 생성해 붙여 넣지 않는다.

이 지도도 같은 원칙으로 만들었다 — TODO 함수의 정답 코드는 넣지 않았다.`,
});
c('allowed-libs', '허용 · 금지 라이브러리', 'torch · numpy · matplotlib · pytest', {
  s: 'PyTorch 기본 모듈로만 만든다 — 토크나이저 · 모델 · 학습 라이브러리는 쓰지 않는다.',
  d: `- 허용: torch, torch.nn, torch.utils.data, numpy, matplotlib, pytest (Python 3.12, PyTorch 2.2 이상)
- 금지: Hugging Face transformers · datasets · tokenizers, sentencepiece, tiktoken, spacy, nltk, lightning, accelerate, 외부 pretrained model, 외부 tokenizer vocabulary

교재가 tiktoken을 쓰는 부분도 이 과제는 [[bpe]]를 직접 구현해 대신한다.`,
});
