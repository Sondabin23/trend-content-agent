# 기술·정책·트렌드 심층 리서치 기반 인스타 카드뉴스 & 블로그 생성 에이전트 (Google ADK)

교재 제12장 「나만의 AI 리서치 분석가 구축」의 구성을 바탕으로, **팩트체크(Fact-Checker)** 및 **인스타 카드뉴스·블로그 자동 생성 + 파일 저장(Content Studio)** 기능을 확장한 Google ADK 멀티 에이전트 프로젝트입니다.

## 1. 설치 및 실행 방법

```bash
# 1) 가상환경 생성 및 활성화 (권장)
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

# 2) 패키지 설치
pip install -r requirements.txt

```

실행 전에 프로젝트 루트에 `.env`를 만들거나 셸 환경 변수를 설정하세요.

- `GOOGLE_API_KEY`
- `GOOGLE_MODEL`
- `TAVILY_API_KEY`
- `CONTENT_OUTPUT_DIR`

프로젝트 루트에서 `adk web`을 실행하세요. 브라우저에서 `http://127.0.0.1:8000`에 접속한 뒤 좌측 상단 에이전트 목록에서 `trend_content_agent`를 선택하세요.

## 2. 사용례 시연(.mp4 녹화) 추천 시나리오

1. **1차 입력 (모호한 주제 던지기)**
   > `2026년 국내 AI 기본법 시행과 생성형 AI 규제 트렌드 조사해서 콘텐츠 만들어줘`
2. **플래너 응답 확인 (`NEED_USER_INPUT` 분기)**
   - `questions_agent`가 생성한 3개의 객관식 질문(조사 관점, 타겟 독자, 콘텐츠 형식: 인스타 카드뉴스 / 블로그 / 둘 다)이 화면에 표시되고, 리서처·팩트체커는 불필요한 검색 없이 대기 상태로 통과합니다.
3. **2차 입력 (선택지 답변)**
   > `1-a, 2-b, 3-c` (예: 실무자/창업자 대상, 인스타 카드뉴스 + 블로그 둘 다)
4. **전체 파이프라인 자동 실행 확인**
   - `brief_agent`: 확정된 `ResearchBrief` 마크다운 출력
   - `researcher_agent`: `think_tool` → `web_search`(Tavily) → `conclude` 자율 루프 실행
   - `fact_checker_agent`: 수집된 수치·정책·출처 URL 교차 검증 요약 출력
   - `writer_agent`: 심층 리서치 요약 보고서 출력
   - `content_studio_agent`: **인스타 카드뉴스 7장 기획안(표지~CTA, 캡션, 해시태그)** + **SEO 블로그 포스팅** 출력 및 `generated_contents/` 폴더에 `.md` 자동 저장
