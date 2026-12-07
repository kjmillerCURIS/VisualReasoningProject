import os
import sys
import random
import copy
import json
import shutil
import argparse
from PIL import Image as PILImage
from openai_utils import GOOGLE_API_KEY
from extract_json import extract_json
import google.generativeai as genai
from tqdm import tqdm
from download_pixmocap_parquets import load_pixmocap_parquets
from download_pixmocap_images import IMAGE_DIR, get_image_path, get_index
from prompt_utils import SYSTEM_PROMPT_PART1, IN_CONTEXT_EXAMPLES, SYSTEM_PROMPT_PART2
from prompt_utils_v2 import SYSTEM_PROMPT_PART1 as SYSTEM_PROMPT_PART1_V2, IN_CONTEXT_EXAMPLES as IN_CONTEXT_EXAMPLES_V2, SYSTEM_PROMPT_PART2 as SYSTEM_PROMPT_PART2_V2
from prompt_utils_v1nocap import SYSTEM_PROMPT_PART1 as SYSTEM_PROMPT_PART1_V1NOCAP, IN_CONTEXT_EXAMPLES as IN_CONTEXT_EXAMPLES_V1NOCAP, SYSTEM_PROMPT_PART2 as SYSTEM_PROMPT_PART2_V1NOCAP


#v1 is the default. The v1 names stay module-level and unaliased, so every existing
#caller keeps the v1 behaviour it already had; v2 is imported under _V2 names so the two
#cannot collide. Pass version='v2' to the functions below to use the v2 prompt instead.
DEFAULT_PROMPT_VERSION = 'v1'
PROMPT_VERSIONS = {
    'v1'      : (SYSTEM_PROMPT_PART1, IN_CONTEXT_EXAMPLES, SYSTEM_PROMPT_PART2),
    'v2'      : (SYSTEM_PROMPT_PART1_V2, IN_CONTEXT_EXAMPLES_V2, SYSTEM_PROMPT_PART2_V2),
    'v1nocap' : (SYSTEM_PROMPT_PART1_V1NOCAP, IN_CONTEXT_EXAMPLES_V1NOCAP, SYSTEM_PROMPT_PART2_V1NOCAP),
}

#whether a version is shown the PixMo-Cap caption at all. The caption is attached here,
#in the message builders, not in prompt_utils -- so a captionless version has to be
#declared here or it would still be fed captions despite its prompt text. v1nocap gets
#NO caption anywhere: not for the query image and not for any in-context example.
PROMPT_VERSION_USES_CAPTION = {
    'v1'      : True,
    'v2'      : True,
    'v1nocap' : False,
}


#returns the (SYSTEM_PROMPT_PART1, IN_CONTEXT_EXAMPLES, SYSTEM_PROMPT_PART2) triple of a version
def get_prompt_version(version=DEFAULT_PROMPT_VERSION):
    if version not in PROMPT_VERSIONS:
        raise ValueError('unknown prompt version %r, expected one of %s' % (version, sorted(PROMPT_VERSIONS)))

    return PROMPT_VERSIONS[version]


#True if this version's prompt includes the caption, False if it is image-only
def uses_caption(version=DEFAULT_PROMPT_VERSION):
    if version not in PROMPT_VERSION_USES_CAPTION:
        raise ValueError('no caption policy for prompt version %r' % (version,))

    return PROMPT_VERSION_USES_CAPTION[version]


GEMINI_MODEL = 'gemini-2.5-pro'
TEMPERATURE = 0.7
MAX_OUTPUT_TOKENS = 4096
MAX_NUM_ATTEMPTS = 3
SAVE_LLM_RAW = False


#returns gemini client
def setup_client():
    genai.configure(api_key=GOOGLE_API_KEY)
    client = genai.GenerativeModel(GEMINI_MODEL)
    return client


#contents is list of messages to gemini
#client is the gemini client
#should return json dict
def call_VLM(messages, client):
    for _ in range(MAX_NUM_ATTEMPTS):
        try:
            response = client.generate_content(messages, generation_config={"temperature": TEMPERATURE, "max_output_tokens": MAX_OUTPUT_TOKENS})
            raw = response.text.strip()
        except Exception as e:
            print(f'VLM error {e}')
            continue

        output = extract_json(raw)
        if output is None:
            print('json error, retrying...')
            continue

        return output, raw

    print('out of retries')
    return None, None


#should look in IMAGE_DIR for possible png images, and convert these to indices (use get_index)
#filter out any that coincide with IN_CONTEXT_EXAMPLES (look at "index" field for image index of each one)
#then, randomly sample num_examples_to_generate of the remaining indices and return
def sample_query_indices(num_examples_to_generate, version=DEFAULT_PROMPT_VERSION):
    _, in_context_examples, _ = get_prompt_version(version)
    icl_indices = set(ex['index'] for ex in in_context_examples)
    image_files = [f for f in os.listdir(IMAGE_DIR) if f.endswith('.png')]
    all_indices = [get_index(os.path.join(IMAGE_DIR, f)) for f in image_files]
    available = [i for i in all_indices if i not in icl_indices]
    return random.sample(available, num_examples_to_generate)


#construct a dict mapping index to the loaded image of that index (you can use get_image_path to get a path from an index)
#use PILImage.open(<image_path>).convert('RGB') to load each image
#this dict must have entries for all the indices in query_indices AND all the indices in IN_CONTEXT_EXAMPLES (see "index" field)
#return the dict
def build_image_cache(query_indices, version=DEFAULT_PROMPT_VERSION):
    _, in_context_examples, _ = get_prompt_version(version)
    icl_indices = [ex['index'] for ex in in_context_examples]
    all_indices = set(query_indices) | set(icl_indices)
    return {index: PILImage.open(get_image_path(index)).convert('RGB') for index in all_indices}


def get_ICL_final_caption(ICL_example, pixmocap_data):
    caption = copy.deepcopy(pixmocap_data[ICL_example['index']]['caption'])
    if 'caption_edits' in ICL_example:
        caption_edits = ICL_example['caption_edits']
        for before in sorted(caption_edits.keys()):
            after = caption_edits[before]
            caption = caption.replace(before, after)

    return caption


#create directories output_dir/ICL/suitable and output_dir/ICL/unsuitable (if not already exist)
#go through each item in IN_CONTEXT_EXAMPLES:
# * if it is suitable ('unsuitable' not in example['output']), copy the image (use get_image_path) to output_dir/ICL/suitable, save the "output" field to output_dir/ICL/suitable/<'%09d'%(index)>-<qnum>-output.json, and pixmocap_data[index]['caption'] to output_dir/ICL/suitable/<'%09d'%(index)>-caption.txt
# ** qnum is meant for cases where mulitple items in IN_CONTEXT_EXAMPLES have the same index. So the first entry you see with a given index, save it with qnum=0, then the next one with that same index save it with qnum=1, etc. You should maintain a dict of qnums, do not rely on the filesystem for this.
# * if it is unsuitable, do the above but with output_dir/ICL/unsuitable instead of output_dir/ICL/suitable
def save_ICL_examples_in_nice_format(pixmocap_data, output_dir, version=DEFAULT_PROMPT_VERSION):
    _, in_context_examples, _ = get_prompt_version(version)
    os.makedirs(os.path.join(output_dir, 'ICL', 'suitable'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'ICL', 'unsuitable'), exist_ok=True)

    qnums = {}
    for example in in_context_examples:
        index = example['index']
        qnum = qnums.get(index, 0)
        qnums[index] = qnum + 1

        suitable = 'unsuitable' not in example['output']
        subdir = os.path.join(output_dir, 'ICL', 'suitable' if suitable else 'unsuitable')

        shutil.copy(get_image_path(index), os.path.join(subdir, '%09d.png' % index))

        with open(os.path.join(subdir, '%09d-%d-output.json' % (index, qnum)), 'w') as f:
            json.dump(example['output'], f, indent=2)

        caption = get_ICL_final_caption(example, pixmocap_data)
        with open(os.path.join(subdir, '%09d-caption.txt' % index), 'w') as f:
            f.write(caption)


#create directories output_dir/generated/suitable and output_dir/generated/unsuitable (if not already exist)
#do the following:
# * if the image was deemed suitable ('unsuitable' not in output), copy the image (use get_image_path(index)) to output_dir/suitable, save output to output_dir/generated/suitable/<'%09d'%(index)>-output.json, save raw to output_dir/generated/suitable/<'%09d'%(index)>-LLM_raw.txt, and save pixmocap_data[index]['caption'] to output_dir/generated/suitable/<'%09d'%(index)>-caption.txt
# * if it is unsuitable, do the above but with output_dir/generated/unsuitable instead of output_dir/generated/suitable
def save_generated_example_in_nice_format(index, qnum, pixmocap_data, output, raw, output_dir):
    os.makedirs(os.path.join(output_dir, 'generated', 'suitable'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'generated', 'unsuitable'), exist_ok=True)

    suitable = 'unsuitable' not in output
    subdir = os.path.join(output_dir, 'generated', 'suitable' if suitable else 'unsuitable')

    shutil.copy(get_image_path(index), os.path.join(subdir, '%09d.png' % index))

    with open(os.path.join(subdir, '%09d-%d-output.json' % (index, qnum)), 'w') as f:
        json.dump(output, f, indent=2)

    if SAVE_LLM_RAW:
        with open(os.path.join(subdir, '%09d-%d-LLM_raw.txt' % (index, qnum)), 'w') as f:
            f.write(raw)

    with open(os.path.join(subdir, '%09d-caption.txt' % index), 'w') as f:
        f.write(pixmocap_data[index]['caption'])


def flip_answers(ICL_example):
    new_options = {'A' : ICL_example['output']['options']['B'], 'B' : ICL_example['output']['options']['A']}
    new_correct_answer = {'A' : 'B', 'B' : 'A'}[ICL_example['output']['correct_answer']]
    ICL_example['output']['options'] = new_options
    ICL_example['output']['correct_answer'] = new_correct_answer
    return ICL_example


#ICL_example is an item from IN_CONTEXT_EXAMPLES
def make_ICL_example_messages(ICL_example, pixmocap_data, image_cache, version=DEFAULT_PROMPT_VERSION):
    ICL_example = copy.deepcopy(ICL_example) #guard against any possible modifications
    if 'unsuitable' not in ICL_example['output']:
        if random.choice([0, 1]):
            ICL_example = flip_answers(ICL_example)

        ICL_example['output']['reasoning'] = ICL_example['output']['reasoning'].replace('CORRECT_ANSWER', ICL_example['output']['correct_answer'])

    messages = []
    messages.append('\nImage:')
    messages.append(image_cache[ICL_example['index']])
    if uses_caption(version):
        caption = get_ICL_final_caption(ICL_example, pixmocap_data)
        messages.append('\nCaption:')
        messages.append('"' + caption + '"')

    messages.append('\nOutput:\n')
    messages.append(json.dumps(ICL_example['output'], indent=2) + '\n')
    return messages


def make_query_example_messages(index, pixmocap_data, image_cache, version=DEFAULT_PROMPT_VERSION):
    messages = []
    messages.append('\nImage:')
    messages.append(image_cache[index])
    if uses_caption(version):
        messages.append('\nCaption:')
        messages.append('"' + pixmocap_data[index]['caption'] + '"')

    return messages


def build_prompt(index, pixmocap_data, image_cache, version=DEFAULT_PROMPT_VERSION):
    part1, in_context_examples, part2 = get_prompt_version(version)
    ICL_examples = random.sample(in_context_examples, len(in_context_examples))
    ICL_messages = []
    for ICL_example in ICL_examples:
        ICL_messages.extend(make_ICL_example_messages(ICL_example, pixmocap_data, image_cache, version=version))

    query_messages = make_query_example_messages(index, pixmocap_data, image_cache, version=version)
    messages = [part1] + ICL_messages + [part2] + query_messages
    return messages


def process_query(index, qnum, pixmocap_data, image_cache, client, output_dir):
    messages = build_prompt(index, pixmocap_data, image_cache)
    output, raw = call_VLM(messages, client)
    if output is None:
        print('could not get index %d qnum %d to work, skipping...' % (index, qnum))
        return

    print(f'{index}-{qnum}: {raw}')
    save_generated_example_in_nice_format(index, qnum, pixmocap_data, output, raw, output_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('num_examples_to_generate', type=int)
    parser.add_argument('random_seed', type=int)
    parser.add_argument('output_dir', type=str)
    parser.add_argument('--num_questions_per_image', type=int, default=1)
    args = parser.parse_args()
    num_examples_to_generate = args.num_examples_to_generate
    random_seed = args.random_seed
    output_dir = args.output_dir
    num_questions_per_image = args.num_questions_per_image

    #setup the gemini client
    client = setup_client()

    #now we load the parquet data, which has the captions
    pixmocap_data = load_pixmocap_parquets()

    #now we sample the images
    random.seed(random_seed)
    query_indices = sample_query_indices(num_examples_to_generate)

    #preload all necessary images (both ICL and query)
    image_cache = build_image_cache(query_indices)

    #save ICL examples in nice format if they haven't been already
    save_ICL_examples_in_nice_format(pixmocap_data, output_dir)

    #now go through the query indices!
    for index in tqdm(query_indices):
        for qnum in range(num_questions_per_image):
            process_query(index, qnum, pixmocap_data, image_cache, client, output_dir)


if __name__ == '__main__':
    main()
