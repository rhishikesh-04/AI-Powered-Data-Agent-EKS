import logging
import psycopg2

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from pydantic import BaseModel, Field

from agents.data_agent import data_agent
from langchain_core.messages import HumanMessage

from utils.sql_validator import (
    SQLValidationError,
    SQLResultLimitError
)


logger = logging.getLogger(__name__)

app = FastAPI(title="AI Data Agent API")


# Request model
class QuestionRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=4000
    )


# Response model
class AgentResponse(BaseModel):

    question: str
    generated_sql: str | None = None
    answer: str


# Safe request validation errors
@app.exception_handler(RequestValidationError)
async def validation_error_handler(
    request: Request,
    exc: RequestValidationError
):

    return JSONResponse(
        status_code=422,
        content={
            "detail": (
                "Invalid request. Provide a question "
                "between 1 and 4000 characters."
            )
        }
    )


@app.get("/health")
def health():

    return {"status": "ok"}


@app.get("/version")
def version():

    return {
        "application": "AI Data Agent",
        "version": "1.0.2"
    }


@app.post("/ask", response_model=AgentResponse)
def ask_question(request: QuestionRequest):

    question = request.question.strip()

    if not question:

        raise HTTPException(
            status_code=422,
            detail="Question cannot be empty"
        )

    try:

        response = data_agent.invoke({
            "messages": [
                HumanMessage(content=question)
            ],
            "route_response": ""
        })

        last_message = response["messages"][-1]

        # Support SQL and ETL result structures
        if isinstance(last_message, dict):

            agent_result = last_message

        else:

            agent_result = {
                "final_answer": last_message.content
            }

        generated_sql = agent_result.get(
            "generated_sql_query"
        )

        # Do not expose empty SQL or unsupported request markers
        if not generated_sql or generated_sql.strip() == "UNSUPPORTED_REQUEST":
             generated_sql = None

        answer = agent_result.get("final_answer")

        # Fallback for nested messages
        if answer is None:

            messages = agent_result.get("messages", [])

            if messages:

                final_message = messages[-1]

                if isinstance(final_message, dict):

                    answer = final_message.get("content")

                else:

                    answer = final_message.content

        if answer is None:

            raise ValueError(
                "Agent did not return a final answer"
            )

        return AgentResponse(
            question=request.question,
            generated_sql=generated_sql,
            answer=str(answer)
        )

    # Result size exceeded
    except SQLResultLimitError:

        logger.warning("SQL result limit exceeded")

        raise HTTPException(
            status_code=422,
            detail=(
                "Query returned too many records. "
                "Please request fewer records."
            )
        ) from None

    # SQL security violation
    except SQLValidationError:

        logger.warning("SQL execution blocked")

        raise HTTPException(
            status_code=400,
            detail="Query rejected by SQL security policy"
        ) from None

    # Database query canceled or timed out
    except psycopg2.errors.QueryCanceled:

        logger.warning("Database query canceled")

        raise HTTPException(
            status_code=504,
            detail="Database query timed out or was canceled"
        ) from None

    # Database lock unavailable
    except psycopg2.errors.LockNotAvailable:

        logger.warning("Database lock unavailable")

        raise HTTPException(
            status_code=503,
            detail="Database is busy. Please try again."
        ) from None

    # Database connection unavailable
    except (
        psycopg2.OperationalError,
        psycopg2.InterfaceError
    ):

        logger.warning("Database operation unavailable")

        raise HTTPException(
            status_code=503,
            detail="Database is temporarily unavailable"
        ) from None

    except HTTPException:

        raise

    # Unexpected internal errors
    except Exception as error:

        logger.error(
            "Request failed: %s",
            type(error).__name__
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to process the request"
        ) from None