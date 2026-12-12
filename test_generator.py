
import json

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from rag_pipeline import get_llm, retrieve_context


def generate_test_cases(
    module,
    vector_store,
    number_of_cases=5
):

    search_query = (
        f"Software requirements, validation rules, "
        f"business rules and testing scenarios "
        f"for the {module} module."
    )

    context, sources = retrieve_context(
        search_query,
        vector_store,
        k=5
    )

    if not context.strip():
        return [], sources

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
You are a software quality assurance engineer.

Generate test cases using only the provided
software requirements.

Include positive, negative and boundary-value
test cases wherever applicable.

Do not invent business requirements.

Every test case must reference a supporting
document source.

Return a JSON object with a key named
"test_cases" containing a list.

Each item must contain these fields:

test_case_id
module
test_type
scenario
test_steps
test_data
expected_result
source

Return an empty list if the requirements
are insufficient.

Return valid JSON only.
"""
        ),
        (
            "human",
            """
Document context:
{context}

Module:
{module}

Maximum number of test cases:
{number_of_cases}
"""
        )
    ])

    llm = get_llm().bind(format="json")

    chain = prompt | llm | StrOutputParser()

    response = chain.invoke({
        "context": context,
        "module": module,
        "number_of_cases": number_of_cases
    })

    try:

        result = json.loads(response)

        if not isinstance(result, dict):
            raise ValueError("Expected a JSON object.")

        test_cases = result.get("test_cases", [])

        if not isinstance(test_cases, list):
            raise ValueError("Invalid test case list.")

        required_fields = {
            "test_case_id",
            "module",
            "test_type",
            "scenario",
            "test_steps",
            "test_data",
            "expected_result",
            "source"
        }

        valid_cases = [
            case for case in test_cases
            if isinstance(case, dict)
            and required_fields.issubset(case)
        ]

        return valid_cases[:number_of_cases], sources

    except (json.JSONDecodeError, ValueError) as error:

        raise ValueError(
            "The model returned an invalid test case "
            "format. Please try again."
        ) from error
