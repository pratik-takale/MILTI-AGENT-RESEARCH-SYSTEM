
import streamlit as st
import time

from agents import (
    build_reader_agent,
    build_search_agent,
    writer_chain,
    critic_chain
)


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="ResearchMind - AI Research Agent",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ==========================================
# 2. LOAD EXTERNAL CSS
# ==========================================

def load_css(file_name):
    try:
        with open(file_name, "r", encoding="utf-8") as file:
            css = file.read()

        st.markdown(
            f"<style>{css}</style>",
            unsafe_allow_html=True
        )

    except FileNotFoundError:
        st.warning(
            f"CSS file '{file_name}' was not found. "
            "Please create style.css in the project folder."
        )


load_css("style.css")


# ==========================================
# 3. SESSION STATE
# ==========================================

if "results" not in st.session_state:
    st.session_state.results = {}

if "last_topic" not in st.session_state:
    st.session_state.last_topic = ""


# ==========================================
# 4. HELPER FUNCTION
# ==========================================

def get_agent_response(result):

    messages = result.get("messages", [])

    for message in reversed(messages):

        if getattr(message, "tool_calls", None):
            continue

        content = getattr(message, "content", "")

        if isinstance(content, str) and content.strip():
            return content

        if isinstance(content, list):

            text_parts = []

            for item in content:

                if isinstance(item, dict):
                    text_parts.append(str(item.get("text", "")))
                else:
                    text_parts.append(str(item))

            extracted_text = "\n".join(text_parts).strip()

            if extracted_text:
                return extracted_text

    return "No response was returned by the agent."



# ==========================================
# 5. HERO SECTION
# ==========================================

st.html("""
<div class="hero">

    <div class="hero-eyebrow">
        ✦ MULTI-AGENT AI RESEARCH PLATFORM ✦
    </div>

    <h1>
        Research<span>Mind</span>
    </h1>

    <p class="hero-sub">
        Intelligent research powered by collaborative AI agents.
        Search the web, extract knowledge, generate professional
        reports and evaluate research quality.
    </p>

</div>

<div class="divider"></div>
""")


# ==========================================
# 6. RESEARCH TOPIC INPUT
# ==========================================

st.markdown(
    '<div class="section-heading">Start Your Research</div>',
    unsafe_allow_html=True
)

st.write(
    "Enter a topic below and let your AI research team do the work."
)

topic = st.text_input(
    "Research Topic",
    placeholder="e.g. Impact of Generative AI on Education",
    key="topic_input"
)

run_btn = st.button(
    "⚡  Generate Research Report",
    use_container_width=True
)

st.caption(
    "Example: Impact of Generative AI on Education — "
    "Benefits, Challenges and Future Opportunities"
)


# ==========================================
# 7. RUN COMPLETE RESEARCH PIPELINE
# ==========================================

if run_btn:

    if not topic.strip():

        st.warning("Please enter a research topic first.")

    else:

        topic_val = topic.strip()

        st.session_state.results = {}
        st.session_state.last_topic = topic_val

        results = {}

        try:

            st.markdown("---")
            st.subheader("Research Pipeline Execution")

            # ==================================
            # STEP 1: SEARCH AGENT
            # ==================================

            with st.status(
                "Step 1: Search Agent is working...",
                expanded=True
            ) as status:

                st.write(
                    "Searching for relevant research information."
                )

                search_agent = build_search_agent()

                search_result = search_agent.invoke({
                    "messages": [
                        {
                            "role": "user",
                            "content": (
                                f"Find relevant, reliable and recent "
                                f"information about: {topic_val}.\n\n"
                                "Find a maximum of 3 relevant sources. "
                                "Include source URLs, important findings "
                                "and supporting evidence. Stay strictly "
                                "within this research topic. "
                                "Keep your final response concise."
                            )
                        }
                    ]
                })

                results["search"] = get_agent_response(
                    search_result
                )[:4000]

                st.session_state.results = results.copy()

                status.update(
                    label="Step 1: Search Agent completed",
                    state="complete"
                )

            st.success("Search Agent completed successfully.")

            # ==================================
            # STEP 2: READER AGENT
            # ==================================

            with st.status(
                "Step 2: Reader Agent is working...",
                expanded=True
            ) as status:

                st.write(
                    "Reading and extracting relevant web content."
                )

                reader_agent = build_reader_agent()

                reader_result = reader_agent.invoke({
                    "messages": [
                        {
                            "role": "user",
                            "content": (
                                f"Research topic: {topic_val}\n\n"
                                "Read the following search results. "
                                "Select a maximum of 2 relevant URLs "
                                "and scrape them using your tool.\n"
                                "Extract important facts, findings "
                                "and source URLs. Avoid unrelated "
                                "information.\n\n"
                                f"Search results:\n"
                                f"{results['search'][:3000]}"
                            )
                        }
                    ]
                })

                results["reader"] = get_agent_response(
                    reader_result
                )[:8000]

                st.session_state.results = results.copy()

                status.update(
                    label="Step 2: Reader Agent completed",
                    state="complete"
                )

            st.success("Reader Agent completed successfully.")

            # ==================================
            # STEP 3: WRITER CHAIN
            # ==================================

            with st.status(
                "Step 3: Writer Chain is working...",
                expanded=True
            ) as status:

                st.write("Preparing the research report.")

                research_combined = (
    f"SEARCH RESULTS:\n"
    f"{results['search'][:2000]}\n\n"
    f"SCRAPED RESEARCH CONTENT:\n"
    f"{results['reader'][:4500]}"
)

                report = writer_chain.invoke({
                    "topic": topic_val,
                    "research": research_combined
                })

                results["writer"] = report

                st.session_state.results = results.copy()

                status.update(
                    label="Step 3: Writer Chain completed",
                    state="complete"
                )

            st.success("Research report generated successfully.")

            # ==================================
            # STEP 4: CRITIC CHAIN
            # ==================================

            with st.status(
                "Step 4: Critic Chain is working...",
                expanded=True
            ) as status:

                st.write("Evaluating the research report.")

                critique = critic_chain.invoke({
                    "topic": topic_val,
                    "report": report[:6000]
                })

                results["critic"] = critique

                st.session_state.results = results.copy()

                status.update(
                    label="Step 4: Critic Chain completed",
                    state="complete"
                )

            st.success("Critic evaluation completed successfully.")

            st.balloons()

        except Exception as e:

            st.session_state.results = results.copy()

            st.error(
                "An error occurred while running the research pipeline."
            )

            st.exception(e)

            st.info(
                "Check your Groq API key, model availability, "
                "internet connection and tool configuration."
            )


# ==========================================
# 8. DISPLAY RESEARCH RESULTS
# ==========================================

results = st.session_state.results

if results:

    st.markdown("---")

    st.markdown(
        '<div class="section-heading">Research Results</div>',
        unsafe_allow_html=True
    )

    st.info(
        f"Research Topic: {st.session_state.last_topic}"
    )

    # SEARCH RESULTS

    if "search" in results:

        with st.expander(
            "🔍 Search Agent Results",
            expanded=False
        ):

            st.markdown(results["search"])

    # READER RESULTS

    if "reader" in results:

        with st.expander(
            "📄 Reader Agent - Scraped Content",
            expanded=False
        ):

            st.markdown(results["reader"])

    # WRITER RESULTS

    if "writer" in results:

        st.markdown(
            '<div class="report-panel">',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="panel-label">'
            '📝 FINAL RESEARCH REPORT'
            '</div>',
            unsafe_allow_html=True
        )

        st.markdown(results["writer"])

        st.markdown("</div>", unsafe_allow_html=True)

        st.download_button(
            label="⬇ Download Research Report",
            data=results["writer"],
            file_name=f"research_report_{int(time.time())}.md",
            mime="text/markdown",
            use_container_width=True
        )

    # CRITIC RESULTS

    if "critic" in results:

        st.markdown(
            '<div class="feedback-panel">',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="panel-label">'
            '🧐 CRITIC FEEDBACK'
            '</div>',
            unsafe_allow_html=True
        )

        st.markdown(results["critic"])

        st.markdown("</div>", unsafe_allow_html=True)


# ==========================================
# 9. FOOTER
# ==========================================

st.markdown("""
<div class="notice">

    ResearchMind | Powered by LangChain, Groq and Streamlit

</div>
""", unsafe_allow_html=True)
