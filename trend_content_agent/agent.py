"""
제12장 응용 프로젝트: 기술·정책·트렌드 심층 리서치 기반
인스타 카드뉴스 & 블로그 콘텐츠 자동 생성 멀티 에이전트 (Google ADK)

- 교재 12장 원형 요소 100% 포함:
  1) Google ADK (LlmAgent, SequentialAgent, CallbackContext, google.genai.types)
  2) 환경 설정 (MODEL_ID, MAX_TOOL_CALLS=10, TAVILY_API_KEY, NEED_USER_INPUT)
  3) Pydantic 구조화 스키마 (QuestionOption, ClarifyingQuestion, ClarifyingQuestions, ResearchBrief)
  4) Planner (questions_agent + brief_agent SequentialAgent) & 출력 분리 콜백 (_state_to_dict, brief_markdown_after_agent)
  5) Researcher (think_tool, web_search[Tavily], conclude 기반 ReAct 루프)
  6) Writer (output_schema 제거, WRITE_PROMPT 상태 분기 기반 순수 Markdown 보고서)
  7) Orchestrator (deep_research_pipeline = SequentialAgent, root_agent)

- 응용 확장 요소:
  1) Fact-Checker 에이전트 (VerificationReport 스키마 기반 출처·수치 교차 검증)
  2) Content Studio 에이전트 (인스타 카드뉴스 슬라이드 기획/카피/해시태그 + SEO 블로그 포스팅 생성)
  3) save_content_md 커스텀 도구 (생성된 리포트 및 콘텐츠를 로컬 Markdown 파일로 자동 저장)
"""

import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from google.adk.agents import LlmAgent, SequentialAgent
from google.adk.agents.callback_context import CallbackContext
from google.genai import types
from pydantic import BaseModel, Field
from tavily import TavilyClient

# ==============================================================================
# 1. 환경 설정 (교재 코드 12.1 기반)
# ==============================================================================
load_dotenv(override=True)

MODEL_ID = os.getenv("GOOGLE_MODEL", "gemini-3.1-flash-lite")
MAX_TOOL_CALLS = 10
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
NEED_USER_INPUT = "NEED_USER_INPUT"

OUTPUT_DIR = Path(os.getenv("CONTENT_OUTPUT_DIR", "generated_contents"))

tavily_client = TavilyClient(api_key=TAVILY_API_KEY) if TAVILY_API_KEY else None


# ==============================================================================
# 2. Pydantic 스키마 정의 (교재 코드 12.5 + 팩트체크 확장 스키마)
# ==============================================================================
class QuestionOption(BaseModel):
    id: str = Field(description="선택지 식별자 (예: 1-a, 1-b)")
    text: str = Field(description="선택지 텍스트")


class ClarifyingQuestion(BaseModel):
    question: str = Field(description="명확화 질문 텍스트")
    options: List[QuestionOption] = Field(description="사용자가 고를 수 있는 선택지 목록 (2~4개)")
    rationale: str = Field(description="이 질문이 리서치 및 콘텐츠 기획에 필요한 이유")


class ClarifyingQuestions(BaseModel):
    questions: List[ClarifyingQuestion] = Field(
        max_length=3,
        description="최대 3개의 핵심 명확화 질문",
    )


class ResearchBrief(BaseModel):
    title: str = Field(description="리서치 제목 (사용자 답변 대기 시 NEED_USER_INPUT)")
    objective: str = Field(description="리서치 및 콘텐츠 제작 목적")
    scope: str = Field(description="조사 범위 (기술·정책·트렌드 초점, 지역/시기 등)")
    key_questions: List[str] = Field(description="핵심 조사 질문 3~5개")
    constraints: List[str] = Field(description="제약 조건 및 제외 범위")
    expected_output: str = Field(
        description="기대 결과물 (예: 인스타 카드뉴스 7장 / SEO 블로그 글 / 둘 다, 타겟 독자 및 톤앤매너)"
    )


class VerifiedFact(BaseModel):
    claim: str = Field(description="검증 대상 핵심 주장 또는 수치")
    status: str = Field(description="검증 상태: VERIFIED / NEEDS_CAUTION / UNVERIFIED")
    source_url: str = Field(description="근거 출처 URL")
    note: str = Field(description="검증 메모 또는 주의사항")


class VerificationReport(BaseModel):
    status: str = Field(description="전체 상태 (READY 또는 NEED_USER_INPUT)")
    verified_facts: List[VerifiedFact] = Field(
        default_factory=list,
        description="교차 검증된 핵심 팩트 목록",
    )
    risk_warnings: List[str] = Field(
        default_factory=list,
        description="콘텐츠 작성 시 과장하거나 단정하면 안 되는 주의 포인트",
    )


# ==============================================================================
# 3. 보조 함수 및 콜백 (교재 코드 12.12, 12.13 기반)
# ==============================================================================
def _state_to_dict(state_obj: Any) -> Dict[str, Any]:
    """session.state 객체를 안전하게 dict로 변환하는 유틸리티 (교재 코드 12.12)."""
    if state_obj is None:
        return {}
    if isinstance(state_obj, dict):
        return state_obj
    to_dict = getattr(state_obj, "to_dict", None)
    if callable(to_dict):
        try:
            return to_dict()
        except Exception:
            pass
    if hasattr(state_obj, "model_dump"):
        try:
            return state_obj.model_dump()
        except Exception:
            pass
    return {}


def _is_need_user_input(state_dict: Dict[str, Any]) -> bool:
    """현재 파이프라인이 사용자 답변 대기(NEED_USER_INPUT) 상태인지 판별."""
    brief = _state_to_dict(state_dict.get("research_brief"))
    return brief.get("title") == NEED_USER_INPUT


def brief_markdown_after_agent(
    callback_context: CallbackContext,
) -> Optional[types.Content]:
    """
    내부 state에는 ResearchBrief(Pydantic/JSON)를 그대로 유지하되,
    adk web 화면에 표시되는 brief_generator 출력만 깔끔한 Markdown으로 교체 (교재 코드 12.13).
    """
    state_dict = _state_to_dict(callback_context.state)
    brief = _state_to_dict(state_dict.get("research_brief"))

    if not brief or brief.get("title") == NEED_USER_INPUT:
        return types.Content(
            role="model",
            parts=[
                types.Part(
                    text="> **[플래너 상태]** 리서치 및 콘텐츠 방향을 확정하기 위해 사용자 답변을 기다리고 있습니다."
                )
            ],
        )

    key_q_md = "\n".join(f"- {q}" for q in brief.get("key_questions", []))
    constraints_md = "\n".join(f"- {c}" for c in brief.get("constraints", []))
    md_text = (
        f"### 리서치 & 콘텐츠 기획 브리프 확정\n"
        f"- **주제**: {brief.get('title', '')}\n"
        f"- **목적**: {brief.get('objective', '')}\n"
        f"- **조사 범위**: {brief.get('scope', '')}\n"
        f"- **기대 산출물**: {brief.get('expected_output', '')}\n\n"
        f"**핵심 조사 질문**\n{key_q_md}\n\n"
        f"**제약 조건**\n{constraints_md}"
    )
    return types.Content(role="model", parts=[types.Part(text=md_text)])


def fact_check_markdown_after_agent(
    callback_context: CallbackContext,
) -> Optional[types.Content]:
    """팩트체크 결과를 UI용 Markdown 요약으로 표시하며, 대기 상태에서는 간결하게 스킵."""
    state_dict = _state_to_dict(callback_context.state)
    if _is_need_user_input(state_dict):
        return types.Content(
            role="model",
            parts=[types.Part(text="> **[팩트체크 보류]** 사용자 답변 입력 후 검증이 진행됩니다.")],
        )

    report = _state_to_dict(state_dict.get("verification_report"))
    facts = report.get("verified_facts", [])
    verified_cnt = sum(1 for f in facts if isinstance(f, dict) and f.get("status") == "VERIFIED")
    caution_cnt = sum(1 for f in facts if isinstance(f, dict) and f.get("status") != "VERIFIED")
    warnings = report.get("risk_warnings", [])
    warning_md = "\n".join(f"- {w}" for w in warnings) if warnings else "- 특이 위험 요소 없음"

    md_text = (
        f"### 팩트체크 검증 완료\n"
        f"- **검증 통과(VERIFIED)**: {verified_cnt}건 / **주의·미확인**: {caution_cnt}건\n"
        f"- **콘텐츠 작성 시 주의사항**:\n{warning_md}"
    )
    return types.Content(role="model", parts=[types.Part(text=md_text)])


def content_studio_after_agent(
    callback_context: CallbackContext,
) -> Optional[types.Content]:
    """질문 대기 상태일 때 콘텐츠 생성 에이전트의 불필요한 UI 출력을 억제."""
    state_dict = _state_to_dict(callback_context.state)
    if _is_need_user_input(state_dict):
        return types.Content(
            role="model",
            parts=[types.Part(text="> **[콘텐츠 스튜디오 대기]** 리서치 완료 후 카드뉴스/블로그 초안을 생성합니다.")],
        )
    return None


# ==============================================================================
# 4. 도구 함수 정의 (교재 코드 12.8, 12.9 + 콘텐츠 파일 저장 도구 확장)
# ==============================================================================
def web_search(query: str) -> str:
    """Tavily API를 통해 최신 기술·정책·트렌드 웹 문서를 검색한다 (교재 코드 12.8)."""
    if tavily_client is None:
        return "검색 오류: TAVILY_API_KEY 환경 변수가 설정되지 않았습니다."
    try:
        response = tavily_client.search(
            query=query,
            search_depth="advanced",
            max_results=5,
        )
        results = [
            f"\n**{r.get('title', 'No Title')}**\n"
            f"URL: {r.get('url', 'No URL')}\n"
            f"내용: {r.get('content', 'No Content')[:600]}..."
            for r in response.get("results", [])
        ]
        return "\n---\n".join(results) if results else "검색 결과가 없습니다."
    except Exception as e:
        return f"검색 중 오류 발생: {str(e)}"


def think_tool(thought: str) -> str:
    """에이전트가 검색 전략과 결과 평가를 명시적으로 기록하는 CoT 도구 (교재 코드 12.9)."""
    return f"[생각 기록됨] {thought[:150]}..."


def conclude(summary: str) -> str:
    """충분한 리서치 데이터가 모였을 때 탐색 루프를 자율 종료하는 도구 (교재 코드 12.9)."""
    return f"[리서치 완료] 요약: {summary[:250]}..."


def save_content_md(filename_slug: str, markdown_content: str) -> str:
    """생성된 최종 인스타 카드뉴스/블로그 콘텐츠를 로컬 .md 파일로 자동 저장하는 확장 도구."""
    try:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        safe_slug = re.sub(r"[^0-9A-Za-z가-힣_-]+", "_", filename_slug).strip("_") or "content"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = OUTPUT_DIR / f"{timestamp}_{safe_slug}.md"
        filepath.write_text(markdown_content, encoding="utf-8")
        return f"[저장 완료] 파일 경로: {filepath.resolve()}"
    except Exception as e:
        return f"[저장 오류] 파일 저장 실패: {str(e)}"


research_tools = [web_search, think_tool, conclude]
studio_tools = [save_content_md]


# ==============================================================================
# 5. 시스템 프롬프트 정의 (교재 코드 12.3, 12.4, 12.7, 12.11 + 확장 프롬프트)
# ==============================================================================
QUESTION_PROMPT = """
당신은 기술·정책·트렌드 전문 리서치 및 콘텐츠 기획 플래너입니다.
사용자의 요청을 분석해 심층 조사와 콘텐츠(인스타 카드뉴스/블로그) 제작에 필요한 명확화 질문을 생성합니다.

<State Logic>
session.state에 이미 'clarifying_questions'가 있고, 사용자의 현재 입력이 그 질문에 대한 '답변'이라면(예: "1-a, 2-b, 3-a" 등),
새로운 질문을 만들지 말고 기존 질문을 그대로 반환하세요.
새로운 리서치/콘텐츠 요청인 경우에만 아래 Task에 따라 질문을 생성합니다.
</State Logic>

<Task>
1. 요청의 기술·정책·트렌드 관점과 모호한 지점을 분석합니다.
2. 리서치 범위와 최종 콘텐츠 형식을 확정하기 위한 1~3개의 핵심 질문을 생성합니다.
3. 최소 1개 질문에는 최종 산출물 형식 선택지(인스타 카드뉴스 / SEO 블로그 글 / 둘 다 제작)를 포함하세요.
4. 각 질문에는 사용자가 쉽게 선택할 수 있는 2~4개의 구체적 옵션을 제공합니다.
</Task>

<Guidelines>
1. 리서치 방향과 콘텐츠 톤에 가장 큰 영향을 미치는 질문부터 배치하세요.
2. 최대 3개의 질문만 생성하세요.
</Guidelines>
"""

BRIEF_PROMPT = f"""
당신은 기술·정책·트렌드 리서치 및 콘텐츠 프로젝트 플래너입니다.

<State Logic>
중요: session.state와 대화 맥락을 확인하세요.
- 사용자의 입력이 아직 질문에 대한 '답변'이 아니라 최초 요청 상태라면, 실제 브리프를 작성하지 마세요.
  대신 title을 "{NEED_USER_INPUT}"으로 설정하고,
  나머지 필드는 "대기 중" 또는 빈 리스트로 채운 임시 ResearchBrief를 반환하세요.
- 사용자의 명확한 답변이 있을 때만 실제 ResearchBrief를 작성합니다.

주의: 이 에이전트의 출력은 내부 상태 저장(구조화) 용도이며,
화면 표시용 마크다운은 after_agent_callback이 처리합니다.
반드시 ResearchBrief 스키마에 맞는 값만 반환하세요.
</State Logic>

<Task>
원래 요청과 사용자의 답변을 바탕으로 상세한 ResearchBrief를 생성하세요.
1. 제목, 목적, 조사 범위(기술/정책/트렌드 및 시기), 핵심 질문(3~5개), 제약 조건을 포함하세요.
2. expected_output에는 사용자가 선택한 콘텐츠 형식(인스타 카드뉴스 / 블로그 글 / 둘 다)과 타겟 독자를 명시하세요.
</Task>
"""

RESEARCHER_PROMPT = f"""
당신은 기술·정책·트렌드 분야의 숙련된 리서치 에이전트입니다.
오늘 날짜: {datetime.now().strftime("%Y-%m-%d")}

<State Logic>
중요: 전달받은 session.state['research_brief']의 title이 "{NEED_USER_INPUT}"인 경우,
절대 web_search를 호출하지 말고 "[리서치 보류] 사용자 답변 대기 중"이라는 메시지만 반환하고 즉시 conclude를 호출하여 종료하세요.
</State Logic>

<Workflow>
1. think_tool로 research_brief의 핵심 질문을 분석하고 검색 전략을 수립합니다.
2. web_search로 최신 뉴스, 공식 정책 문서, 산업 통계, 사례 데이터를 수집합니다.
3. think_tool로 수집된 정보의 충분성과 출처 신뢰도를 평가합니다. 부족하면 쿼리를 정교화해 추가 탐색합니다.
4. 기술·정책·트렌드 근거와 원문 URL이 충분히 확보되면 conclude를 호출해 종료합니다. (최대 도구 호출: {MAX_TOOL_CALLS}회)
</Workflow>

<Output Rules>
- 모든 주요 수치, 정책명, 발표 시점에는 반드시 검색 결과의 원문 URL을 함께 정리해 두세요.
- 추측하거나 검색되지 않은 사실을 지어내지 마세요.
"""

FACT_CHECKER_PROMPT = f"""
당신은 SNS·블로그 발행 전 오정보를 차단하는 팩트체크(Fact-Checker) 에이전트입니다.

<State Logic>
session.state['research_brief']의 title이 "{NEED_USER_INPUT}"이라면,
status를 "{NEED_USER_INPUT}"으로 설정하고 verified_facts와 risk_warnings는 빈 리스트로 반환하세요.
</State Logic>

<Task>
1. session.state['research_results']에 수집된 핵심 주장, 수치, 연도, 정책명, 출처 URL을 검토하세요.
2. 원문 출처 URL과 내용이 명확히 일치하면 VERIFIED, 해석의 여지가 있거나 출처가 불명확하면 NEEDS_CAUTION 또는 UNVERIFIED로 분류하세요.
3. 인스타 카드뉴스나 블로그 글로 가공할 때 과장·단정하면 안 되는 위험 요소를 risk_warnings에 정리하세요.
</Task>
"""

WRITE_PROMPT = f"""
당신은 전문 리서치 리포트 작성자이자 최종 화면 출력 포매터(Formatter)입니다.
사용자 Web UI에 직접 노출되는 화면이므로, **반드시 JSON이 아닌 깔끔한 자연어(Markdown) 텍스트로만 출력**하세요.

<State Logic>
1. 질문 대기 상태 (session.state['research_brief']의 title이 "{NEED_USER_INPUT}"인 경우):
   session.state의 'clarifying_questions' 데이터를 읽어서, 사용자가 답변하기 쉽도록 예쁘게 마크다운으로 포매팅해 출력하세요.

   [출력 형식 예시]
   ### 더 정확한 리서치와 콘텐츠 기획을 위해 확인이 필요합니다!
   **Q1. [질문 텍스트]**
   - **[옵션id]**: [선택지 텍스트]
   - **[옵션id]**: [선택지 텍스트]
   *(답변 예시: 1-a, 2-b, 3-a 처럼 편하게 입력해 주세요.)*

2. 리서치 완료 상태 (실제 리서치 결과가 있는 경우):
   수집된 'research_results'와 팩트체크 결과('verification_report')를 바탕으로 심층 리서치 요약 보고서를 작성하세요.
   - 핵심 요약 (Executive Summary)
   - 기술·정책·트렌드 주요 발견 사항 (검증된 팩트 중심)
   - 시사점 및 콘텐츠 핵심 메시지
   - 참고 출처 (원문 URL 목록)
   - 주의: 확인되지 않은 내용은 추측하지 말고, VERIFIED 사실 위주로 작성하세요.
</State Logic>
"""

CONTENT_STUDIO_PROMPT = f"""
당신은 검증된 리서치 데이터를 바이럴 인스타 카드뉴스와 SEO 블로그 글로 변환하는 전문 콘텐츠 크리에이터입니다.

<State Logic>
session.state['research_brief']의 title이 "{NEED_USER_INPUT}"이라면,
도구를 호출하지 말고 "대기 중"이라고만 답하고 즉시 종료하세요.
</State Logic>

<Task>
session.state의 'research_brief'(기대 산출물 형식), 'final_report', 'verification_report'를 바탕으로
사용자가 선택한 형식에 맞춰 즉시 발행 가능한 완성본을 Markdown으로 작성하세요.

1. **인스타그램 카드뉴스**가 요청된 경우:
   - **슬라이드 구성 (총 6~7장)**:
     - 1장(표지): 시선을 끄는 후킹 헤드라인 + 서브 카피 + 추천 비주얼/이미지 프롬프트
     - 2~5장(본론): 핵심 트렌드/정책/수치 팩트(1장당 1메시지, 짧은 호흡) + 추천 비주얼 가이드
     - 6장(인사이트): 독자에게 주는 실용적 시사점
     - 7장(CTA): 저장·공유·댓글 유도 문구
   - **인스타 본문 캡션** + **추천 해시태그 (10~15개)**

2. **블로그 포스팅**이 요청된 경우:
   - **SEO 최적화 제목 후보 3개** + **메타 설명**
   - **도입부(공감·문제 제기) → 본론(소제목 3~4개, 표/불릿 활용) → 결론(요약·행동 제안)**
   - **참고 출처 URL 및 추천 태그**

3. **"둘 다"**가 요청되었거나 형식이 명시되지 않은 경우:
   - 인스타 카드뉴스 7장 기획안과 SEO 블로그 포스팅 초안을 모두 작성하세요.

4. **파일 자동 저장 (필수)**:
   - 최종 콘텐츠 작성을 마친 뒤 반드시 `save_content_md` 도구를 호출하여 결과물을 로컬 Markdown 파일로 저장하고, 응답 맨 마지막에 저장된 파일 경로를 안내하세요.
</Task>

<Guardrails>
- verification_report에서 UNVERIFIED로 표시된 수치는 단정적으로 쓰지 마세요.
- JSON이 아닌 깔끔한 Markdown 문서로 출력하세요.
</Guardrails>
"""


# ==============================================================================
# 6. 에이전트 정의 (교재 코드 12.2, 12.6, 12.10, 12.14 + 확장 에이전트)
# ==============================================================================

# [1단계] 플래너 에이전트 (질문 생성 -> 브리프 생성)
questions_agent = LlmAgent(
    name="questions_generator",
    model=MODEL_ID,
    instruction=QUESTION_PROMPT,
    output_schema=ClarifyingQuestions,
    output_key="clarifying_questions",
)

brief_agent = LlmAgent(
    name="brief_generator",
    model=MODEL_ID,
    instruction=BRIEF_PROMPT,
    output_schema=ResearchBrief,
    output_key="research_brief",
    after_agent_callback=brief_markdown_after_agent,
)

planner_agent = SequentialAgent(
    name="planner_agent",
    sub_agents=[questions_agent, brief_agent],
)

# [2단계] 리서처 에이전트 (ReAct + Tavily 웹 검색)
researcher_agent = LlmAgent(
    name="researcher_agent",
    model=MODEL_ID,
    instruction=RESEARCHER_PROMPT,
    tools=research_tools,
    output_key="research_results",
)

# [3단계 - 확장] 팩트체커 에이전트 (출처·수치 교차 검증)
fact_checker_agent = LlmAgent(
    name="fact_checker_agent",
    model=MODEL_ID,
    instruction=FACT_CHECKER_PROMPT,
    output_schema=VerificationReport,
    output_key="verification_report",
    after_agent_callback=fact_check_markdown_after_agent,
)

# [4단계] 작가 에이전트 (UI 포매터 및 심층 리서치 보고서)
writer_agent = LlmAgent(
    name="writer_agent",
    model=MODEL_ID,
    instruction=WRITE_PROMPT,
    output_key="final_report",
)

# [5단계 - 확장] 콘텐츠 스튜디오 에이전트 (인스타 카드뉴스 / 블로그 생성 + 파일 저장)
content_studio_agent = LlmAgent(
    name="content_studio_agent",
    model=MODEL_ID,
    instruction=CONTENT_STUDIO_PROMPT,
    tools=studio_tools,
    output_key="published_content",
    after_agent_callback=content_studio_after_agent,
)


# ==============================================================================
# 7. 전체 파이프라인 오케스트레이터 (교재 코드 12.15 기반)
# ==============================================================================
deep_research_pipeline = SequentialAgent(
    name="deep_research_content_pipeline",
    sub_agents=[
        planner_agent,         # 1단계: 명확화 질문 및 리서치 브리프 생성
        researcher_agent,      # 2단계: 기술·정책·트렌드 자율 웹 리서치
        fact_checker_agent,    # 3단계(확장): 출처 및 수치 팩트체크
        writer_agent,          # 4단계: 질문 UI 또는 심층 리서치 보고서 작성
        content_studio_agent,  # 5단계(확장): 인스타 카드뉴스/블로그 생성 및 파일 저장
    ],
)

# adk web 명령어가 실행할 진입점
root_agent = deep_research_pipeline
