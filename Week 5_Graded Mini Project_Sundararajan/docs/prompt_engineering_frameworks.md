# Prompt Engineering Frameworks

COSTAR prompting is a structured prompt framework that helps provide clear instructions to an AI system and improve the quality of its responses.

## COSTAR Framework

- **C — Context:** Provide the background, relevant information, and constraints.
- **O — Objective:** Explain the specific task or outcome you want.
- **S — Style:** Describe the preferred writing or presentation style.
- **T — Tone:** Specify the desired personality or emotional tone.
- **A — Audience:** Identify who the response is for.
- **R — Response:** Define the expected format or deliverable.

## Example

**Context:** I am creating a capstone project for a Python course.

**Objective:** Suggest a project idea that uses an AI agent and a database.

**Style:** Provide a concise technical overview.

**Tone:** Professional and practical.

**Audience:** University instructor and fellow students.

**Response:** Return three ideas with a title, problem statement, architecture, and dataset.

Using separate labeled sections makes it easier for the AI to follow complex requirements and keeps answers consistent.

## RCTCO Framework

RCTCO is another structured prompt framework that separates an instruction into role, context, task, constraints, and output.

- **R — Role:** Assign the AI a role or area of expertise.
- **C — Context:** Describe the situation, background, and relevant facts.
- **T — Task:** State the action you want the AI to perform.
- **C — Constraints:** Specify rules, limitations, and requirements.
- **O — Output:** Define the expected format, level of detail, and deliverable.

### RCTCO Example

**Role:** Act as a Python software engineering instructor.

**Context:** The audience is completing a capstone project that uses FastAPI and an AI agent.

**Task:** Create a project evaluation rubric.

**Constraints:** Use clear criteria, keep the rubric to one page, and avoid generic language.

**Output:** Return a Markdown table containing criteria, excellent, satisfactory, and needs-improvement columns.

## Prompt Chaining

Prompt chaining is a technique that divides a complex task into a sequence of smaller prompts. Each prompt builds on the result of the previous one, allowing the AI to focus on one stage at a time.

### Typical Chain

1. **Analyze:** Extract requirements, facts, or key concepts from the source material.
2. **Plan:** Create an outline or list of steps based on the analysis.
3. **Generate:** Produce the requested content using the plan.
4. **Review:** Check the output for accuracy, completeness, consistency, and formatting.
5. **Refine:** Improve the result based on the review feedback.

### Example

**Prompt 1:** Summarize the requirements for a FastAPI application.

**Prompt 2:** Using the summary, create an implementation plan.

**Prompt 3:** Using the plan, write the application code.

**Prompt 4:** Review the code for bugs and missing requirements.

### Benefits

- Breaks complex tasks into manageable stages
- Makes intermediate reasoning and results easier to inspect
- Improves control over style and output format
- Allows errors to be identified before later stages continue
- Makes prompts easier to reuse and maintain

## Graph Prompting

Graph prompting asks an AI to represent a problem as a graph of connected elements rather than a linear sequence of ideas. It is useful for modeling relationships, dependencies, workflows, and knowledge structures.

A graph contains:

- **Nodes:** Entities, concepts, tasks, or events.
- **Edges:** Relationships or dependencies between nodes.
- **Attributes:** Optional labels or properties associated with nodes and edges.

### Example

**Prompt:** Represent a software deployment process as a directed graph.

Use nodes for **Code Commit**, **Automated Tests**, **Build**, **Approval**, and **Deployment**. Use edges to show the required order and indicate which node fails if a step is unsuccessful.

**Response format:**

```text
Code Commit -> Automated Tests -> Build -> Approval -> Deployment
```

Graph prompting is especially useful for architecture diagrams, dependency analysis, decision paths, system design, and retrieval tasks that involve linked data.

## ReAct Prompting

**ReAct** means **Reasoning and Acting**. It is a prompting pattern for tasks where an AI needs to gather information or use tools as it works. The AI alternates between deciding what to do, taking an action, and using the resulting observation to choose the next step.

### ReAct Cycle

1. **Reason:** Briefly identify what information or action is needed next.
2. **Act:** Use an available tool, such as a search, API, or calculator.
3. **Observe:** Inspect the tool's result.
4. **Repeat or answer:** Continue if more steps are needed; otherwise, respond with the result.

### Example

**Task:** Check the current weather for the user's city and recommend suitable clothing.

- **Reason:** I need the current conditions for the specified city.
- **Act:** Query a weather service for that city.
- **Observe:** The service reports cold temperatures and rain.
- **Answer:** Recommend warm, waterproof clothing based on those conditions.

ReAct is useful for tool-using agents, research, troubleshooting, and other tasks that depend on current or external information. Tool actions should be limited to what the task requires, and the final answer should be based on observed results rather than assumptions.
