import os
import sys


SYSTEM_PROMPT_PART1 = """
You are an expert in generating challenging visual reasoning questions for VLMs.
Given an image and a very detailed caption describing it, you must come up with an interesting visual reasoning question about the image.
Solving this question should require complex, high-level reasoning about the image, such as:
 * figuring out why something is occuring in the image
 * predicting what a specific action in the scene might lead to
 * figuring out what the POV agent should do in this scene
 * speculating about possible objects out-of-frame
 * speculating about some likely attribute of the POV agent
 * speculating about the intent of a person/animal/agent in the scene

 The question should have two possible choices, A and B, one of them correct and one incorrect.
 
 Your question MUST fulfill the following requirements:
 * The question must be answerable: When given (question, image, caption), it should be obvious which of A vs B is correct.
 * The question must require VISUAL reasoning: When given only the question (and no image or caption), both A and B should sound equally plausible.
 * All visual cues required for solving the question MUST be explicitly mentioned in the caption. You should only use the image to double-check and ground them.
 * The question should ideally rely on multiple visual cues. For example, a relationship or comparison between multiple objects, mulitple attributes of an object, multiple scene attributes, a combination of object attributes and scene attributes, etc.
 * The visual cues involved must NOT be explicitly mentioned in the question or A or B.

 The image given to you may be unsuitable for generating such questions (it comes from a source dataset that has MANY unsuitable images!). You should look at both the image AND the caption, and if EITHER one suggests the image is unsuitable, flag it as unsuitable. It is better to flag an image as unsuitable than to generate an easy or low-quality question.

If you can generate a good question, please give your output as a JSON dict with the following keys:
 * "question": the text of the question
 * "options": a dict with keys "A" and "B", mapping to the text of the possible choices
 * "reasoning": an explanation of how to solve the question, mentioning the visual cues that are used
 * "correct_answer": the correct answer, either "A" or "B"

If the image is unsuitable, or you cannot generate a high-quality question, you should instead output a JSON dict with the following keys:
 * "unsuitable": an explanation of why the image is unsuitable.

Here are some examples:

"""

SYSTEM_PROMPT_PART2 = """

Now please generate a question (or flag as unsuitable) for the following image and caption:

"""


IN_CONTEXT_EXAMPLES = []

#bird looking right
IN_CONTEXT_EXAMPLES.append({'index' : 0, 'output' : {'question' : 'Which out-of-frame object is more likely?', 'options' : {'A' : 'a prey animal to the left', 'B' : 'a potential mate to the right'}, 'reasoning' : 'The image shows a bird looking right. Both prey and mate would be attractive to it, but only the mate on the right explains why it is looking right, so the answer is CORRECT_ANSWER.', 'correct_answer' : 'A'}})

#moving motorcycle
IN_CONTEXT_EXAMPLES.append({'index' : 1, 'output' : {'question' : 'Does the person taking the picture have their foot on the ground?', 'options' : {'A' : 'yes', 'B' : 'no'}, 'reasoning' : 'The image is from the POV of a motorcyclist, and the background is blurry, suggesting the motorcyclist is moving, so they would not have their foot on the ground. Therefore the answer is CORRECT_ANSWER.', 'correct_answer' : 'B'}})

#home makeover 0
IN_CONTEXT_EXAMPLES.append({'index' : 41, 'output' : {'question' : 'Which house is the "before" in this "before-and-after" picture?', 'options' : {'A' : 'top', 'B' : 'bottom'}, 'reasoning' : 'The house in the bottom is in better condition, the lawn looks healthier, the bushes are less overgrown. This suggests that the bottom is "after" and the top is "before", therefore the answer is CORRECT_ANSWER.', 'correct_answer' : 'A'}})

#home makeover 1
IN_CONTEXT_EXAMPLES.append({'index' : 41, 'output' : {'question' : 'Why does the image on top have more bushes?', 'options' : {'A' : 'it is a more vegetated part of the country', 'B' : 'it is from before they were removed'}, 'reasoning' : 'The two images are views of the same house, therefore they are the same part of the country, before and after the makeover in which the overgrown bushes were removed. The correct answer is CORRECT_ANSWER.', 'correct_answer' : 'B'}})

#forest surveyor
IN_CONTEXT_EXAMPLES.append({'index' : 48, 'output' : {'question' : 'What is the person in this image likely more concerned about?', 'options' : {'A' : 'getting shot', 'B' : 'getting mauled'}, 'reasoning' : 'The person is in a forest, where they could get shot by a hunter or mauled by an animal. However, they are wearing an orange fluorescent vest, likely to be visible to any hunters. They do not have anything to defend themselves from wild animals, suggesting that mauling is less of a concern. So the correct answer is CORRECT_ANSWER.', 'correct_answer' : 'A'}})

#anime fighters
IN_CONTEXT_EXAMPLES.append({'index' : 147, 'output' : {'question' : 'Who is more likely to win in a fight?', 'options' : {'A' : 'the person with the arm tattoo', 'B' : 'the person with the "good for health" jacket'}, 'reasoning' : 'The person with the "good for health" jacket is standing and has a gun. The person with the arm tattoo is seated and has a sword. Guns are more powerful than swords, and standing gives more mobility than sitting. Therefore the correct answer is CORRECT_ANSWER.', 'correct_answer' : 'B'}})

#firehose on road
IN_CONTEXT_EXAMPLES.append({'index' : 148, 'output' : {'question' : 'As the POV driver, what should I do?', 'options' : {'A' : 'keep driving forward to keep the road clear', 'B' : 'stop and wait for instructions'}, 'reasoning' : 'It is important to keep the road clear during an emergency. However, there is a firehose across the road, and driving over it might damage it or impede the firefighting effort. So the correct answer is CORRECT_ANSWER', 'correct_answer' : 'B'}})

#unsuitable - jojoba
IN_CONTEXT_EXAMPLES.append({'index' : 26, 'output' : {'unsuitable' : 'There is only one object, the Jojoba oil, and neither it nor the scene have any semantically meaningful attributes that could lead to an interesting question, making this an unsuitable image.'}})

#unsuitable - text-based
IN_CONTEXT_EXAMPLES.append({'index' : 27, 'output' : {'unsuitable' : 'Almost all of the information in this image is in the form of text, making it more like a table than an image, and unsuitable for creating visual reasoning tasks.'}})

#unsuitable - mug
IN_CONTEXT_EXAMPLES.append({'index' : 30, 'output' : {'unsuitable' : 'The image is a single object on a white background. That format is unsuitable for visual reasoning.'}})

#unsuitable - avocado birthday card
IN_CONTEXT_EXAMPLES.append({'index' : 42, 'output' : {'unsuitable' : 'The image is a like a bag of cliparts pasted onto a white background. They all follow a theme but do not have any meaningful relationships with each other or attributes that lead to interesting questions, so the image is unsuitable.'}})

#unsuitable - jquery text-based
IN_CONTEXT_EXAMPLES.append({'index' : 39, 'output' : {'unsuitable' : 'Almost all of the information in this image is in the form of text, making it more like a table than an image, and unsuitable for creating visual reasoning tasks.'}})

#unsuitable - covid charts
IN_CONTEXT_EXAMPLES.append({'index' : 8, 'output' : {'unsuitable' : 'The image is a series of charts and text, making it unsuitable for creating visual reasoning tasks.'}})

#unsuitable - turtle in grass
IN_CONTEXT_EXAMPLES.append({'index' : 50, 'output' : {'unsuitable' : 'The image depicts a turtle in some grass and leaves. Although the scene does have some attributes (outdoors; daytime; likely autumn), these are not enough to lead to interesting questions, so the image is unsuitable.'}})

#unsuitable - soleil logo
IN_CONTEXT_EXAMPLES.append({'index' : 59, 'output' : {'unsuitable' : 'The image only has a logo on a burlap texture. It is not possible to generate interesting questions from this, so the image is unsuitable.'}})

#unsuitable - meme
IN_CONTEXT_EXAMPLES.append({'index' : 64, 'output' : {'unsuitable' : 'The image is in meme format (picture with text above/below/next to it), making it unsuitable for our task.'}})

#unsuitable - baking molds
IN_CONTEXT_EXAMPLES.append({'index' : 73, 'output' : {'unsuitable' : 'The image has some baking molds of different colors, some lemon slices, and herb sprigs. Although there is color and spatial information, none of it leads to interesting visual reasoning questions, making the image unsuitable.'}})

#unsuitable - collage
IN_CONTEXT_EXAMPLES.append({'index' : 175757, 'output' : {'unsuitable' : 'The image is a collage with many tiles. Collages are not a suitable format for visual reasoning.'}})

#unsuitable - computer generated wing on white background
IN_CONTEXT_EXAMPLES.append({'index' : 241247, 'output' : {'unsuitable' : 'The image is a single object on a white background. That format is unsuitable for visual reasoning.'}})

#unsuitable - primarily text
IN_CONTEXT_EXAMPLES.append({'index' : 453418, 'output' : {'unsuitable' : 'The image is primarily text, making it unsuitable for visual reasoning.'}})

#unsuitable - primarily text
IN_CONTEXT_EXAMPLES.append({'index' : 63, 'output' : {'unsuitable' : 'The image is primarily text, making it unsuitable for visual reasoning.'}})
