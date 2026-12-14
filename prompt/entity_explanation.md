## Task Instruction
Complete the entity explanation task.
Given a CONTEXT, provide a contextual explanation for the ENTITY.
The explanation should clearly identify:
The Entity Category ,The Functional Role ,The Relational Link. The return format is JSON: {ENTITY: “explanation”}.
# Demonstrations
## Input:
CONTEXT: "the sole survivor , 9-year-old ruben van assouw of the netherlands , returned home saturday without his parents and 11-year-old brother , who perished in the disaster ." ENTITY: ruben van assouw. 
## Output:
{"ruben van assouw" : "ruben van assouw is a person (survivor) who originated from the Netherlands and lost his family in the disaster."}
## Input:
CONTEXT: "[E11] jamie leigh jones [E12] , now 22 , says that after she was raped by multiple men at a kbr camp in the green zone , the company put her under guard in a shipping container with a bed and warned her that if she left [E21] iraq [E22] for medical treatment , she 'd be out of a job ." ENTITY:iraq. 
## Output:
{"iraq" : "iraq is a country (location) where the KBR camp is situated and where the individual was being held."}

# Query
## Input:
CONTEXT: "{context}", ENTITY: "{entity}".
## Output: