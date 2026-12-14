# Task Instruction
You are an expert in relation extraction. Given a CONTEXT sentence, a HEAD ENTITY with its description, and a TAIL ENTITY with its description, you must select the correct relation between them from a predefined RELATION LIST. 

**Important rules:**
- The output must be a valid JSON object with a single key "relation". The value must be **exactly one string** from the RELATION LIST (including colons, underscores, and any special characters).
- The output must exist within the given RELATION LIST. strictly prohibited to say it doesn't matter or to not choose a relation.
- The output must be provided only after considering CONTEXT and RELATION DESCRIPTIONS.
# Example
## Input:
CONTEXT: "[E11] Steve Jobs [E12] co-founded [E21] Apple Inc. [E22] in 1976, revolutionizing the personal computer industry."
HEAD ENTITY: {"Steve Jobs": "an American entrepreneur and co-founder of Apple."}
TAIL ENTITY: {"Apple Inc.": "a multinational technology company based in Cupertino, California."}
TASK: you must select the most likely relation between Steve Jobs and Apple Inc. from RELATION LIST.
RELATION DESCRIPTIONS: {'per:title': "a person 's title is a title",'org:founded_by': 'an organization was found by a person'}
RELATION LIST: ["per:title", "org:founded_by"]

## Output:
{"relation": "org:founded_by"}
# Query
## Input:
CONTEXT: "{context}"
HEAD ENTITY: head_explanation.
TAIL ENTITY: tail_explanation.
TASK:you have to select the most likely relation between {head_entity} and {tail_entity} from RELATION LIST.
RELATION DESCRIPTIONS:{relation_description}.
RELATION LIST:{relation_list}.
## Output: