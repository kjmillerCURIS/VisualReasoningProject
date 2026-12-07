import os
import sys


SYSTEM_PROMPT_PART1 = """
You are an expert in generating challenging visual reasoning questions for VLMs.
Given an image and a very detailed caption describing it, you must come up with an interesting visual reasoning question about the image.
Solving this question should require complex, high-level reasoning about the image, such as:
 * predicting the outcome of a hypothetical scenario based on the image
 * inferring information not explicitly shown in the image
 * inferring the role of someone in the image
 * inferring the purpose or use-case of something in the image
 * inferring somone's state of mind in the image
Importantly, the above things should only be doable with MULTIPLE visual cues. We do NOT want questions where you can get the answer by looking at a single object, or a single attribute, or just the image style/theme. Questions like that are BAD!

The question should have two possible choices, A and B, one of them correct and one incorrect.
 
Your question MUST fulfill ALL of the following requirements:
 * The question must be answerable: When given (question, image, caption), it should be obvious which of A vs B is correct.
 * The question must require VISUAL reasoning: When given only the question (and no image or caption), both A and B should sound equally plausible.
 * All visual cues required for solving the question MUST be explicitly mentioned in the caption. You should only use the image to double-check and ground them.
 * The visual cues involved must NOT be explicitly mentioned in the question or A or B. The question must require complex, high-level reasoning where the key visual cues are NOT explicitly mentioned.
 * Solving the question MUST require looking at the question, NOT just matching A or B to the image. This can be done by keeping A and B very short.
 * MOST IMPORTANT REQUIREMENT: Solving the question MUST require MULTIPLE visual cues. It must NOT be solvable with any one visual cue. If you can figure out the answer from just one visual cue, that means it's a BAD question!

There is a 90% chance that the image you get will be unsuitable for generating questions that meet all of these requirements. In that extremely common case, you should output a JSON dict with the following keys:
 * "unsuitable": an explanation of why the image is unsuitable.

In the rare event that the image is suitable, you should output a JSON dict with the following keys:
 * "question": the text of the question
 * "options": a dict with keys "A" and "B", mapping to the text of the possible choices
 * "reasoning": an explanation of how to solve the question, mentioning the visual cues that are used
 * "correct_answer": the correct answer, either "A" or "B"

It is extremely dangerous to generate a bad question. Only generate a question if you are absolutely sure it meets all the requirements.

Here are some examples:

"""

SYSTEM_PROMPT_PART2 = """

Now please generate output for the following image and caption:

"""


IN_CONTEXT_EXAMPLES_SUITABLE, IN_CONTEXT_EXAMPLES_UNSUITABLE = [], []

#------------SUITABLE-------------

#anime fighters (weapons)
#(I am choosing the separate the "weapons" and "poses" rationales so the VLM doesn't feel a need to look for multiple explanations in everything)
#(This runs the risk that the VLM might generate bad examples where the answer is ambiguous because of a conflicting cue that it ignored)
#(As a compromise, I am choosing to have a "no conflicts" part of the reasoning for the suitables)
#(If the VLM still generates bad examples, I could add a second stage to try and flag those)
IN_CONTEXT_EXAMPLES_SUITABLE.append({'index' : 147, 'output' : {'question' : 'Who is more likely to win in a fight?', 'options' : {'A' : 'the person with the arm tattoo', 'B' : 'the person with the "good for health" jacket'}, 'reasoning' : 'The person with the "good for health" jacket has a gun. The person with the arm tattoo has a sword. Guns are more powerful than swords. The only other meaningful visual cue is pose - the jacket person is standing, the tattoo person is seated - and that does not conflict the jacket-person\'s weapon advantage. Therefore the correct answer is CORRECT_ANSWER.', 'correct_answer' : 'B'}})

#anime fighters (poses)
IN_CONTEXT_EXAMPLES_SUITABLE.append({'index' : 147, 'output' : {'question' : 'Who is more likely to win in a fight?', 'options' : {'A' : 'the person with the arm tattoo', 'B' : 'the person with the "good for health" jacket'}, 'reasoning' : 'The person with the "good for health" jacket is standing. The person with the arm tattoo is seated. Standing offers better mobility which is advantageous in a fight. The only other meaningful visual cue is weapons - the jacket person has a gun, the tattoo person has a sword - and that does not conflict the jacket-person\'s pose advantage. Therefore the correct answer is CORRECT_ANSWER.', 'correct_answer' : 'B'}})

#hair and mustache
#(editing the caption to remove shortcuts)
IN_CONTEXT_EXAMPLES_SUITABLE.append({'index' : 631231, 'caption_edits' : {' young gentleman ' : ' man ', ' bleach blonde hair.' : ' white hair.'}, 'output' : {'question' : 'Which item does the person more likely have in their bathroom?', 'options' : {'A' : 'blowdryer', 'B' : 'bleach'}, 'reasoning' : 'The person has white hair, which could be its natural color or a result of bleaching. However, they also have a black mustache which suggests that their natural hair color is black, so the white hair would be a result of bleaching. There are no other visual cues that contradict this conclusion - nothing that would require a blowdryer or preclude the use of bleach. Therefore the correct answer is CORRECT_ANSWER.', 'correct_answer' : 'B'}})

#seal trainer vs guest
IN_CONTEXT_EXAMPLES_SUITABLE.append({'index' : 412092, 'output' : {'question' : 'What is the most likely role of the person on the ground?', 'options' : {'A' : 'They are a park trainer.', 'B' : 'They are a guest at the park.'}, 'reasoning' : 'The woman on the ground is interacting with a seal and wearing a life vest. Both of these things are plausible for either a trainer or a guest. However, if we group people by attire we get two groups. The first group is the man and woman standing in the left side of the image, both wearing blue shirt and black shorts. The second group is the woman on the ground and ten children on the bridge, all wearing red life vests. The first group is more likely park staff, due to its smaller cardinality, matching outfits, and lack of children. The second group is more likely guests. So the woman on the ground is more likely a guest. There are no other visual cues that contradict this conclusion, so the correct answer is CORRECT_ANSWER.', 'correct_answer' : 'B'}})

#whale knife (eye)
#(another one with two rationales, which I'm splitting)
IN_CONTEXT_EXAMPLES_SUITABLE.append({'index' : 368507, 'output' : {'question' : 'What part of the animal is used to perform the object\'s main function?', 'options' : {'A' : 'Its head.', 'B' : 'Its tail.'}, 'reasoning' : 'The object is a knife that is shaped like a whale. The main function of a knife is to cut, which is done with the sharp edge of the blade. There is a hole near the top of the blade resembling an eye, so the blade is most likely the head of the whale. The only other relevant visual cue is that the handle has a wavy shape, suggesting the handle (the non-functional part) is the tail. So there is no contradiction. The correct answer is CORRECT_ANSWER', 'correct_answer' : 'A'}})

#whale knife (wavy handle)
IN_CONTEXT_EXAMPLES_SUITABLE.append({'index' : 368507, 'output' : {'question' : 'What part of the animal is used to perform the object\'s main function?', 'options' : {'A' : 'Its head.', 'B' : 'Its tail.'}, 'reasoning' : 'The object is a knife that is shaped like a whale. The main function of a knife is to cut, which is done with the sharp edge of the blade. The handle (the non-functional part) has a wavy shape, suggesting it is the tail and the blade is the head. The only other relevant visual cue is the hole near the top of the blade resembling an eye, which does not conflict its role as the head. So the correct answer is CORRECT_ANSWER', 'correct_answer' : 'A'}})

#reaction guys meme
IN_CONTEXT_EXAMPLES_SUITABLE.append({'index' : 739, 'output' : {'question' : 'What is the significance of the transient object on the left?', 'options' : {'A' : 'It is liked.', 'B' : 'It is disliked.'}, 'reasoning' : 'The top panel pairs an image of a purple cloud-like formation with a photo of men wiht stoic expressions. The bottom panel pairs an image of the same purple cloud-like formation plus a yellow and orange star/sun with a photo of the same men cheering enthusiastically. The yellow and orange object is the transient one, and its presence gets a more positive reaction than its absence, so it is liked. There are no visual cues that contradict this conclusion, so the correct answer is CORRECT_ANSWER.', 'correct_answer' : 'A'}})

#-----------UNSUITABLE------------

#unsuitable - jojoba
IN_CONTEXT_EXAMPLES_SUITABLE.append({'index' : 26, 'output' : {'unsuitable' : 'There is only one object, the Jojoba oil, and neither it nor the scene have any semantically meaningful attributes that could lead to an interesting question that relies on multiple visual cues.'}})

#unsuitable - text-based
IN_CONTEXT_EXAMPLES_SUITABLE.append({'index' : 27, 'output' : {'unsuitable' : 'Almost all of the information in this image is in the form of text, making it unsuitable for visual reasoning tasks.'}})

#unsuitable - mug
IN_CONTEXT_EXAMPLES_UNSUITABLE.append({'index' : 30, 'output' : {'unsuitable' : 'The image is a single object on a white background. It is impossible to find mulitple visual cues that a question would rely on.'}})

#unsuitable - avocado birthday card
IN_CONTEXT_EXAMPLES_UNSUITABLE.append({'index' : 42, 'output' : {'unsuitable' : 'The image consists of many independent objects on a white background. It is impossible to find mulitple visual cues that a question would jointly rely on.'}})

#unsuitable - jquery text-based
IN_CONTEXT_EXAMPLES_UNSUITABLE.append({'index' : 39, 'output' : {'unsuitable' : 'Almost all of the information in this image is in the form of text, making it unsuitable for visual reasoning tasks.'}})

#unsuitable - covid charts
IN_CONTEXT_EXAMPLES_UNSUITABLE.append({'index' : 8, 'output' : {'unsuitable' : 'The image is mainly charts and text, making it unsuitable for creating visual reasoning tasks.'}})

#unsuitable - turtle in grass
IN_CONTEXT_EXAMPLES_UNSUITABLE.append({'index' : 50, 'output' : {'unsuitable' : 'The image depicts a turtle in some grass and leaves on an autumn day. It is impossible to find an answerable question that jointly relies on multiple of these visual cues.'}})

#unsuitable - soleil logo
IN_CONTEXT_EXAMPLES_UNSUITABLE.append({'index' : 59, 'output' : {'unsuitable' : 'The image only has a logo on a burlap texture. These are independent features that cannot be jointly required by a question.'}})

#unsuitable - meme with text
IN_CONTEXT_EXAMPLES_UNSUITABLE.append({'index' : 64, 'output' : {'unsuitable' : 'The image has one face and a lot of text. It is impossible to find multiple visual cues that a question would rely on.'}})

#unsuitable - baking molds
IN_CONTEXT_EXAMPLES_UNSUITABLE.append({'index' : 73, 'output' : {'unsuitable' : 'The image has some baking molds of different colors, some lemon slices, and herb sprigs. Although there is color and spatial information, it is impossible to find a question that jointly relies on multiple of these visual cues.'}})

#unsuitable - collage
IN_CONTEXT_EXAMPLES_UNSUITABLE.append({'index' : 175757, 'output' : {'unsuitable' : 'The image has a bunch of completely independent tiles. It is impossible to find multiple visual cues from these that a question would jointly rely on.'}})

#unsuitable - computer generated wing on white background
IN_CONTEXT_EXAMPLES_UNSUITABLE.append({'index' : 241247, 'output' : {'unsuitable' : 'The image is a single object on a white background. It is impossible to find multiple visual cues that a question would rely on.'}})

#unsuitable - primarily text
IN_CONTEXT_EXAMPLES_UNSUITABLE.append({'index' : 453418, 'output' : {'unsuitable' : 'Almost all of the information in this image is in the form of text, making it unsuitable for visual reasoning tasks.'}})

#unsuitable - primarily text
IN_CONTEXT_EXAMPLES_UNSUITABLE.append({'index' : 63, 'output' : {'unsuitable' : 'The image is all text, making it unsuitable for visual reasoning tasks.'}})

#unsuitable (from v1) - bee and flowers
IN_CONTEXT_EXAMPLES_UNSUITABLE.append({'index' : 82353, 'output' : {'unsuitable' : 'The image contains a bee, two red flowers, and one purple flower. It is impossible to form a question that jointly relies on multiple of these visual cues.'}})

#unsuitable (from v1) - woman in dress in front of film industry backdrop
IN_CONTEXT_EXAMPLES_UNSUITABLE.append({'index' : 96747, 'output' : {'unsuitable' : 'The image contains a woman wearing a dress and high heels, on blue carpet in front of a film festival banner. It is impossible to find a question that jointly relies on multiple of these visual cues.'}})

#unsuitable (from v1) - japanese temple scene
IN_CONTEXT_EXAMPLES_UNSUITABLE.append({'index' : 101732, 'output' : {'unsuitable' : 'The image contains a majestic temple in a forest scene. It is impossible to find a question that jointly relies on multiple visual cues from this image.'}})

#unsuitable (from v1) - repeating tools
IN_CONTEXT_EXAMPLES_UNSUITABLE.append({'index' : 288433, 'output' : {'unsuitable' : 'The image contains independent, repeating tools on a solid-color background. It is impossible to form a question that would rely on multiple visual cues from this.'}})

#unsuitable (from v1) - too much text
IN_CONTEXT_EXAMPLES_UNSUITABLE.append({'index' : 357921, 'output' : {'unsuitable' : 'Almost all of the information in this image is in the form of text, making it unsuitable for visual reasoning tasks.'}})

#unsuitable (from v1) - broken glass
IN_CONTEXT_EXAMPLES_UNSUITABLE.append({'index' : 367467, 'output' : {'unsuitable' : 'The image shows two shards of broken glass with black mold on them. All of the visual cues point to poor condition and hazard, so any question about those things could be answered with just one cue. And any question comparing different hazards would be unanswerable.'}})

#unsuitable (from v1) - ship in ice
IN_CONTEXT_EXAMPLES_UNSUITABLE.append({'index' : 599992, 'output' : {'unsuitable' : 'The image shows a ship on ice and a man standing on the ice with a shovel or weapon. Any answerable question about the image could be answered by looking at just the ship or just the man.'}})

#unsuitable (from v1) - extremely simple video game
IN_CONTEXT_EXAMPLES_UNSUITABLE.append({'index' : 661310, 'output' : {'unsuitable' : 'The image is a screenshot of an extremely simple scene from an old video game. It is too simple for suitable questions to be found.'}})

#unsuitable (from v1) - another extremely simple video game
IN_CONTEXT_EXAMPLES_UNSUITABLE.append({'index' : 130360, 'output' : {'unsuitable' : 'The image is a screenshot of an extremely simple scene from an old video game. It is too simple for suitable questions to be found.'}})

IN_CONTEXT_EXAMPLES = IN_CONTEXT_EXAMPLES_SUITABLE + IN_CONTEXT_EXAMPLES_UNSUITABLE
