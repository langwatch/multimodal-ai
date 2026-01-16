"""
Scenario tests for the multimodal AI agent.

Tests end-to-end functionality of file processing and conversational responses.
"""

import os
from pathlib import Path

import pytest
import scenario
from agno.media import File

# Import the agent creation function
from app.main import create_agent


# Path to the test fixtures (PDF and CSV files)
FIXTURES_DIR = Path(__file__).parent.parent.parent / "files"
PDF_PATH = FIXTURES_DIR / "steve_jobs.pdf"
EMPLOYEE_CSV_PATH = FIXTURES_DIR / "employee_database.csv"


def extract_file_info_from_message(message: dict) -> list[dict]:
    """Extract file info (URLs or paths) from message content."""
    file_infos = []
    content = message.get("content", "")

    # Handle structured content (list format)
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict):
                # Check for file_url type (remote URL)
                if item.get("type") == "file_url":
                    file_url = item.get("file_url", {})
                    if isinstance(file_url, dict) and "url" in file_url:
                        file_infos.append({"type": "url", "value": file_url["url"]})
                # Check for file_path type (local file)
                elif item.get("type") == "file_path":
                    file_path = item.get("file_path", {})
                    if isinstance(file_path, dict) and "path" in file_path:
                        file_infos.append({"type": "path", "value": file_path["path"]})

    return file_infos


def get_text_content_from_message(message: dict) -> str:
    """Extract text content from message."""
    content = message.get("content", "")

    # Handle structured content (list format)
    if isinstance(content, list):
        text_parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                text_parts.append(item.get("text", ""))
            elif isinstance(item, str):
                text_parts.append(item)
        return " ".join(text_parts)

    return str(content)


class MultimodalAgentAdapter(scenario.AgentAdapter):
    """Adapter for the multimodal agent that handles file inputs."""

    def __init__(self):
        self.agent = create_agent()

    async def call(self, input_data: scenario.AgentInput) -> scenario.AgentReturnTypes:
        # Get the last user message
        last_message = input_data.messages[-1]

        # Extract files from all messages in the conversation
        files = []
        for msg in input_data.messages:
            if msg.get("role") == "user":
                file_infos = extract_file_info_from_message(msg)
                for info in file_infos:
                    if info["type"] == "url":
                        files.append(File(url=info["value"]))
                    elif info["type"] == "path":
                        files.append(File(filepath=Path(info["value"])))

        # Get the text content from the last message
        text_content = get_text_content_from_message(last_message)

        # Run the agent
        if files:
            response = self.agent.run(text_content, files=files)
        else:
            response = self.agent.run(text_content)

        return response.content


@pytest.mark.agent_test
@pytest.mark.asyncio
async def test_pdf_summarize():
    """Test that the agent can summarize a PDF document."""

    scenario.configure(default_model="openai/gpt-4o")

    assert PDF_PATH.exists(), f"PDF not found at {PDF_PATH}"

    result = await scenario.run(
        name="PDF Summarization",
        description="Test that the agent can read a PDF document and provide a concise summary of its contents.",
        agents=[
            MultimodalAgentAdapter(),
            scenario.UserSimulatorAgent(),
            scenario.JudgeAgent(criteria=[
                "Agent should provide a clear summary of the PDF contents",
                "Summary should capture the key information from the document",
                "Response should be well-organized and easy to read",
            ])
        ],
        script=[
            scenario.message({
                "role": "user",
                "content": [
                    {"type": "text", "text": "Please summarize this PDF document for me."},
                    {"type": "file_path", "file_path": {"path": str(PDF_PATH)}}
                ]
            }),
            scenario.agent(),
            scenario.succeed("Agent successfully summarized the PDF document."),
        ],
    )

    assert result.success, f"Scenario failed: {result.reasoning}"


@pytest.mark.agent_test
@pytest.mark.asyncio
async def test_pdf_extract_key_points():
    """Test that the agent can extract key points from a PDF."""

    scenario.configure(default_model="openai/gpt-4o")

    assert PDF_PATH.exists(), f"PDF not found at {PDF_PATH}"

    result = await scenario.run(
        name="PDF Key Points Extraction",
        description="Test that the agent can identify and extract the most important points from a PDF document.",
        agents=[
            MultimodalAgentAdapter(),
            scenario.UserSimulatorAgent(),
            scenario.JudgeAgent(criteria=[
                "Agent should identify and list key points from the document",
                "Key points should be relevant and accurately extracted",
                "Response should be presented in a clear, bulleted or numbered format",
            ])
        ],
        script=[
            scenario.message({
                "role": "user",
                "content": [
                    {"type": "text", "text": "What are the key points in this document? List them out for me."},
                    {"type": "file_path", "file_path": {"path": str(PDF_PATH)}}
                ]
            }),
            scenario.agent(),
            scenario.succeed("Agent successfully extracted key points from the PDF."),
        ],
    )

    assert result.success, f"Scenario failed: {result.reasoning}"


@pytest.mark.agent_test
@pytest.mark.asyncio
async def test_pdf_answer_specific_question():
    """Test that the agent can answer specific questions about PDF content."""

    scenario.configure(default_model="openai/gpt-4o")

    assert PDF_PATH.exists(), f"PDF not found at {PDF_PATH}"

    result = await scenario.run(
        name="PDF Question Answering",
        description="Test that the agent can answer specific questions based on the content of a PDF document.",
        agents=[
            MultimodalAgentAdapter(),
            scenario.UserSimulatorAgent(),
            scenario.JudgeAgent(criteria=[
                "Agent should directly answer the question asked",
                "Answer should be based on information found in the PDF",
                "Response should be accurate and relevant to the question",
            ])
        ],
        script=[
            scenario.message({
                "role": "user",
                "content": [
                    {"type": "text", "text": "Based on this document, what skills or technologies are mentioned?"},
                    {"type": "file_path", "file_path": {"path": str(PDF_PATH)}}
                ]
            }),
            scenario.agent(),
            scenario.succeed("Agent successfully answered the question based on PDF content."),
        ],
    )

    assert result.success, f"Scenario failed: {result.reasoning}"


# =============================================================================
# CSV Employee Database Tests
# =============================================================================

@pytest.mark.agent_test
@pytest.mark.asyncio
async def test_csv_employee_summary():
    """Test that the agent can analyze employee CSV and provide a summary."""

    scenario.configure(default_model="openai/gpt-4o")

    assert EMPLOYEE_CSV_PATH.exists(), f"Employee CSV not found at {EMPLOYEE_CSV_PATH}"

    result = await scenario.run(
        name="Employee Database Summary",
        description="Test that the agent can process an employee database CSV and provide a comprehensive summary of the workforce.",
        agents=[
            MultimodalAgentAdapter(),
            scenario.UserSimulatorAgent(),
            scenario.JudgeAgent(criteria=[
                "Agent should identify the total number of employees",
                "Agent should mention the different departments present",
                "Agent should provide relevant statistics or insights about the data",
            ])
        ],
        script=[
            scenario.message({
                "role": "user",
                "content": [
                    {"type": "text", "text": "Please analyze this employee database and give me a summary. How many employees are there? What departments exist?"},
                    {"type": "file_path", "file_path": {"path": str(EMPLOYEE_CSV_PATH)}}
                ]
            }),
            scenario.agent(),
            scenario.succeed("Agent successfully analyzed the employee database and provided a summary."),
        ],
    )

    assert result.success, f"Scenario failed: {result.reasoning}"


@pytest.mark.agent_test
@pytest.mark.asyncio
async def test_csv_salary_analysis():
    """Test that the agent can analyze salary data from the CSV."""

    scenario.configure(default_model="openai/gpt-4o")

    assert EMPLOYEE_CSV_PATH.exists(), f"Employee CSV not found at {EMPLOYEE_CSV_PATH}"

    result = await scenario.run(
        name="Salary Analysis",
        description="Test that the agent can analyze salary information from the employee database and provide insights.",
        agents=[
            MultimodalAgentAdapter(),
            scenario.UserSimulatorAgent(),
            scenario.JudgeAgent(criteria=[
                "Agent should provide salary-related statistics (average, range, or by department)",
                "Agent should present the information in a clear and organized manner",
                "Response should include actual numbers from the data",
            ])
        ],
        script=[
            scenario.message({
                "role": "user",
                "content": [
                    {"type": "text", "text": "Can you analyze the salary data in this employee database? What's the average salary? Which department has the highest paid employees?"},
                    {"type": "file_path", "file_path": {"path": str(EMPLOYEE_CSV_PATH)}}
                ]
            }),
            scenario.agent(),
            scenario.succeed("Agent successfully analyzed salary data and provided insights."),
        ],
    )

    assert result.success, f"Scenario failed: {result.reasoning}"


@pytest.mark.agent_test
@pytest.mark.asyncio
async def test_csv_department_breakdown():
    """Test that the agent can provide a department-wise breakdown."""

    scenario.configure(default_model="openai/gpt-4o")

    assert EMPLOYEE_CSV_PATH.exists(), f"Employee CSV not found at {EMPLOYEE_CSV_PATH}"

    result = await scenario.run(
        name="Department Breakdown",
        description="Test that the agent can analyze the employee database and provide a breakdown by department including headcount and roles.",
        agents=[
            MultimodalAgentAdapter(),
            scenario.UserSimulatorAgent(),
            scenario.JudgeAgent(criteria=[
                "Agent should list the departments with employee counts",
                "Agent should mention job titles or roles within departments",
                "Information should be accurate based on the CSV data",
            ])
        ],
        script=[
            scenario.message({
                "role": "user",
                "content": [
                    {"type": "text", "text": "Give me a breakdown of employees by department. How many people work in each department and what are their roles?"},
                    {"type": "file_path", "file_path": {"path": str(EMPLOYEE_CSV_PATH)}}
                ]
            }),
            scenario.agent(),
            scenario.succeed("Agent provided accurate department breakdown."),
        ],
    )

    assert result.success, f"Scenario failed: {result.reasoning}"


@pytest.mark.agent_test
@pytest.mark.asyncio
async def test_csv_performance_insights():
    """Test that the agent can analyze performance ratings from the CSV."""

    scenario.configure(default_model="openai/gpt-4o")

    assert EMPLOYEE_CSV_PATH.exists(), f"Employee CSV not found at {EMPLOYEE_CSV_PATH}"

    result = await scenario.run(
        name="Performance Insights",
        description="Test that the agent can analyze performance ratings and identify top performers or patterns.",
        agents=[
            MultimodalAgentAdapter(),
            scenario.UserSimulatorAgent(),
            scenario.JudgeAgent(criteria=[
                "Agent should identify high performers based on performance ratings",
                "Agent should provide relevant insights about performance distribution",
                "Response should reference actual employee names or statistics",
            ])
        ],
        script=[
            scenario.message({
                "role": "user",
                "content": [
                    {"type": "text", "text": "Who are the top performers in this company based on the performance ratings? Are there any patterns you notice?"},
                    {"type": "file_path", "file_path": {"path": str(EMPLOYEE_CSV_PATH)}}
                ]
            }),
            scenario.agent(),
            scenario.succeed("Agent successfully identified top performers and provided insights."),
        ],
    )

    assert result.success, f"Scenario failed: {result.reasoning}"
