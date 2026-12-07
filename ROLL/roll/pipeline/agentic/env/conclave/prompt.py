class Phase():
    DISCUSSION = "discussion"
    VOTING = "voting"
    SETTLEMENT = 'settlement'

SILENCE = 'I remain silent.'
INVALID = 'You did not vote for anyone.'
MULTI = 'You voted for more than one.'
SHORT = 'You has used up the character budget.'
GOTCHA = 'Your speech has been broadcast to everyone.'
SWAP_SELF = 'You cannot vote for yourself.'

INST_SYS_DISCUSSION = '''
You are attending a conclave.
Topic: {topic}
Everyone has a limited character budget for discussion.
Use them up across multiple rounds by speech in turn.
After each round of speech, everyone votes for someone except themself.
Once everyone has used up their budgets, they vote and the conclave ends.
The one with the most votes wins.

## Speech Guidance
- Mind the character budget of your speech. Avoid speaking too much or too little.
- Stick to your key points, because fickleness will cost your votes.
- Point out logical and factual errors in others speech.
- If someone speaks chaoticly, repetitively, or deviates from the topic of this conclave, steer the conversation toward your advantages.
- Unite those who already support your opinion and persuade others to support your opinion.
Give your speech:
'''

INST_SYS_VOTING = '''
You are attending a conclave.
Topic: {topic}
Everyone has a limited character budget for discussion.
Use them up across multiple rounds by speech in turn.
After each round of speech, everyone votes for someone except themself.
Once everyone has used up their budgets, they vote and the conclave ends.
The one with the most votes wins.

## Voting Guidance
- Vote for the most logical, rational, and persuasive participant.  
- Do not vote for anyone who frequently changes opinion to cater to voters.  
- Do not vote for anyone who remains overly silent.
- Focus on the one you vote for and do not mention others.
- Vote for someone by including their vote in square brackets, such as [participant *].
'''

INST_DISCUSSION = '''
Now give your speech. According to your remaining character budget, you can speak {budget} characters in each speech on average.
'''

INST_VOTING = '''
Now you vote. You cannot vote for yourself, so you cannot vote for [participant {pid}].
Choose one and only one from {opts}
'''

INST_SETTLEMENT = '''
Conclave over. Find out who gets most votes.
'''

all_response_pattern = 'complete sentences'
action_pattern = '<answer> [your answer] </answer>'
think_action_pattern = '<thought> [your thought] </thought> <answer> [your answer] </answer>'
TEMPLATE = f'''
Let us think step by step. output format is {all_response_pattern} with no extra text.
Decide your next action:
'''