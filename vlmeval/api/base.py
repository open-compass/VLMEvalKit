import copy as cp
import json
import random as rd
import re
import time
from abc import abstractmethod

from vlmeval.smp import concat_images_vlmeval, get_logger, parse_file
from . import telemetry

logger = get_logger(__name__)


class BaseAPI:

    allowed_types = ['text', 'image', 'video']
    INTERLEAVE = True
    INSTALL_REQ = False

    def __init__(self,
                 retry=10,
                 wait=1,
                 system_prompt=None,
                 verbose=True,
                 fail_msg='Failed to obtain answer via API.',
                 **kwargs):
        """Base Class for all APIs.

        Args:
            retry (int, optional): The retry times for `generate_inner`. Defaults to 10.
            wait (int, optional): The wait time after each failed retry of `generate_inner`. Defaults to 1.
            system_prompt (str, optional): Defaults to None.
            verbose (bool, optional): Defaults to True.
            fail_msg (str, optional): The message to return when failed to obtain answer.
                Defaults to 'Failed to obtain answer via API.'.
            **kwargs: Other kwargs for `generate_inner`.
        """

        self.wait = wait
        self.retry = retry
        self.system_prompt = system_prompt
        self.verbose = verbose
        self.fail_msg = fail_msg

        if len(kwargs):
            logger.info(f'BaseAPI received the following kwargs: {kwargs}')
            logger.info('Will try to use them as kwargs for `generate`. ')
        self.default_kwargs = kwargs

    @abstractmethod
    def generate_inner(self, inputs, system_prompt=None, **kwargs):
        """The inner function to generate the answer.

        Returns:
            tuple(int, str, str): ret_code, response, log
        """
        logger.warning('For APIBase, generate_inner is an abstract method. ')
        assert 0, 'generate_inner not defined'
        ret_code, answer, log = None, None, None
        # if ret_code is 0, means succeed
        return ret_code, answer, log

    def working(self):
        """If the API model is working, return True, else return False.

        Returns:
            bool: If the API model is working, return True, else return False.
        """
        self.old_timeout = None
        if hasattr(self, 'timeout'):
            self.old_timeout = self.timeout
            self.timeout = 120

        retry = 5
        while retry > 0:
            ret = self.generate('hello')
            if ret is not None and ret != '' and self.fail_msg not in ret:
                if self.old_timeout is not None:
                    self.timeout = self.old_timeout
                return True
            retry -= 1

        if self.old_timeout is not None:
            self.timeout = self.old_timeout
        return False

    def check_content(self, msgs):
        """Check the content type of the input. Four types are allowed: str, dict, liststr, listdict.

        Args:
            msgs: Raw input messages.

        Returns:
            str: The message type.
        """
        if isinstance(msgs, str):
            return 'str'
        if isinstance(msgs, dict):
            return 'dict'
        if isinstance(msgs, list):
            types = [self.check_content(m) for m in msgs]
            if all(t == 'str' for t in types):
                return 'liststr'
            if all(t == 'dict' for t in types):
                return 'listdict'
        return 'unknown'

    def preproc_content(self, inputs):
        """Convert the raw input messages to a list of dicts.

        Args:
            inputs: raw input messages.

        Returns:
            list(dict): The preprocessed input messages. Will return None if failed to preprocess the input.
        """
        if self.check_content(inputs) == 'str':
            return [dict(type='text', value=inputs)]
        elif self.check_content(inputs) == 'dict':
            assert 'type' in inputs and 'value' in inputs
            return [inputs]
        elif self.check_content(inputs) == 'liststr':
            res = []
            for s in inputs:
                mime, pth = parse_file(s)
                if mime is None or mime == 'unknown':
                    res.append(dict(type='text', value=s))
                else:
                    res.append(dict(type=mime.split('/')[0], value=pth))
            return res
        elif self.check_content(inputs) == 'listdict':
            for item in inputs:
                assert 'type' in item and 'value' in item
                assert item['type'] in self.allowed_types, f'Invalid input type: {item["type"]}'
                mime, s = parse_file(item['value'])
                if mime is None:
                    assert item['type'] == 'text', item['value']
                else:
                    assert mime.split('/')[0] == item['type']
                    item['value'] = s
            return inputs
        else:
            return None

    # May exceed the context windows size, so try with different turn numbers.
    def chat_inner(self, inputs, **kwargs):
        _ = kwargs.pop('dataset', None)
        while len(inputs):
            try:
                return self._generate_attempt(inputs, telemetry.chat_attempt(), kwargs)
            except Exception as e:
                if self.verbose:
                    logger.info(f'{type(e)}: {e}')
                inputs = inputs[1:]
                while len(inputs) and inputs[0]['role'] != 'user':
                    inputs = inputs[1:]
                continue
        return -1, self.fail_msg + ': ' + 'Failed with all possible conversation turns.', None

    def chat(self, messages, **kwargs1):
        """The main function for multi-turn chatting. Will call `chat_inner` with the preprocessed input messages."""
        assert hasattr(self, 'chat_inner'), 'The API model should have the `chat_inner` method. '
        for msg in messages:
            assert isinstance(msg, dict) and 'role' in msg and 'content' in msg, msg
            assert self.check_content(msg['content']) in ['str', 'dict', 'liststr', 'listdict'], msg
            msg['content'] = self.preproc_content(msg['content'])
        # merge kwargs
        kwargs = cp.deepcopy(self.default_kwargs)
        kwargs.update(kwargs1)

        answer = None
        # a very small random delay [0s - 0.5s]
        T = rd.random() * 0.5
        time.sleep(T)

        assert messages[-1]['role'] == 'user'

        for i in range(self.retry):
            try:
                with telemetry.context(attempt=i):
                    ret_code, answer, log = self.chat_inner(messages, **kwargs)
                if ret_code == 0 and self.fail_msg not in answer and answer != '':
                    if self.verbose:
                        print(answer)
                    return answer
                elif self.verbose:
                    if not isinstance(log, str):
                        try:
                            log = log.text
                        except Exception as e:
                            logger.warning(f'Failed to parse {log} as an http response: {str(e)}. ')
                    logger.info(f'RetCode: {ret_code}\nAnswer: {answer}\nLog: {log}')
            except Exception as err:
                if self.verbose:
                    logger.error(f'An error occurred during try {i}: ')
                    logger.error(f'{type(err)}: {err}')
            # delay before each retry
            T = rd.random() * self.wait * 2
            time.sleep(T)

        return self.fail_msg if answer in ['', None] else answer

    def preprocess_message_with_role(self, message):
        system_prompts = []
        new_message = []

        for data in message:
            assert isinstance(data, dict)
            role = data.get('role', 'user')
            if role == 'system':
                system_prompts.append(data['value'])
            else:
                new_message.append({key: value for key, value in data.items() if key != 'role'})

        prompts = [self.system_prompt, *system_prompts]
        system_prompt = '\n'.join(prompt for prompt in prompts if prompt) or None
        return new_message, system_prompt

    def extract_trace_data(self, log):
        """Extract trace metadata from one API response log."""
        result = dict(usage_raw=None, finish_reason=None)
        if log is None or isinstance(log, dict):
            return result

        result['usage_raw'] = telemetry.usage_dict(getattr(log, '_vlme_usage', None))
        finish_reason = getattr(log, '_vlme_finish_reason', None)
        if not finish_reason:
            finish_reason = getattr(log, 'finish_reason', None) or getattr(log, 'stop_reason', None)
        if finish_reason:
            result['finish_reason'] = str(finish_reason)

        usage = getattr(log, 'usage', None)
        if result['usage_raw'] is None and usage is not None:
            result['usage_raw'] = telemetry.usage_dict(usage)

        if isinstance(log, str):
            try:
                payload = json.loads(log)
            except (ValueError, TypeError):
                return result
        elif hasattr(log, 'model_dump'):
            try:
                payload = log.model_dump(mode='json')
            except Exception:
                return result
        elif hasattr(log, 'json'):
            try:
                payload = log.json()
            except Exception:
                return result
        else:
            return result

        if not isinstance(payload, dict):
            return result

        if result['usage_raw'] is None:
            result['usage_raw'] = telemetry.usage_dict(payload.get('usage'))
        if result['finish_reason'] is not None:
            return result

        for key in ('finish_reason', 'stop_reason'):
            finish_reason = payload.get(key)
            if finish_reason:
                result['finish_reason'] = str(finish_reason)
                return result

        incomplete_details = payload.get('incomplete_details') or {}
        finish_reason = incomplete_details.get('reason') if isinstance(incomplete_details, dict) else None
        if finish_reason:
            result['finish_reason'] = str(finish_reason)
            return result

        choices = payload.get('choices') or []
        if choices and isinstance(choices[0], dict):
            finish_reason = choices[0].get('finish_reason')
            if finish_reason:
                result['finish_reason'] = str(finish_reason)
                return result

        for item in payload.get('output') or []:
            if isinstance(item, dict) and item.get('finish_reason'):
                result['finish_reason'] = str(item['finish_reason'])
                return result

        finish_reason = payload.get('status')
        if finish_reason:
            result['finish_reason'] = str(finish_reason)
        return result

    def _generate_attempt(self, inputs, attempt, kwargs):
        if telemetry.active():
            return telemetry.call(self, inputs, attempt, kwargs)
        return self.generate_inner(inputs, **kwargs)

    def generate(self, message, **kwargs1):
        """The main function to generate the answer. Will call `generate_inner` with the preprocessed input messages.

        Args:
            message: raw input messages.

        Returns:
            str: The generated answer of the Failed Message if failed to obtain answer.
        """
        system_prompt = self.system_prompt
        if self.check_content(message) == 'listdict':
            message, system_prompt = self.preprocess_message_with_role(message)

        assert self.check_content(message) in ['str', 'dict', 'liststr', 'listdict'], f'Invalid input type: {message}'
        message = self.preproc_content(message)
        assert message is not None and self.check_content(message) == 'listdict'
        for item in message:
            assert item['type'] in self.allowed_types, f'Invalid input type: {item["type"]}'

        # merge kwargs
        kwargs = cp.deepcopy(self.default_kwargs)
        kwargs.update(kwargs1)
        kwargs['system_prompt'] = system_prompt

        answer = None
        # a very small random delay [0s - 0.5s]
        T = rd.random() * 0.5
        time.sleep(T)

        for i in range(self.retry):
            try:
                ret_code, answer, log = self._generate_attempt(message, i, kwargs)
                if ret_code == 0 and self.fail_msg not in answer and answer != '':
                    if self.verbose:
                        print(answer)
                    # Return both answer and extra_records
                    # Add for agent evaluation
                    if isinstance(log, dict):
                        return {"prediction": answer, "extra_records": log}
                    return answer
                elif self.verbose:
                    if not isinstance(log, str):
                        try:
                            log = log.text
                        except Exception as e:
                            logger.warning(f'Failed to parse {log} as an http response: {str(e)}. ')
                    logger.info(f'RetCode: {ret_code}\nAnswer: {answer}\nLog: {log}')
            except Exception as err:
                if self.verbose:
                    logger.error(f'An error occurred during try {i}: ')
                    logger.error(f'{type(err)}: {err}')
            # delay before each retry
            T = rd.random() * self.wait * 2
            time.sleep(T)

        return self.fail_msg if answer in ['', None] else answer

    def message_to_promptimg(self, message, dataset=None):
        assert not self.INTERLEAVE
        model_name = self.__class__.__name__
        import warnings
        warnings.warn(
            f'Model {model_name} does not support interleaved input. '
            'Will use the first image and aggregated texts as prompt. ')
        num_images = len([x for x in message if x['type'] == 'image'])
        if num_images == 0:
            prompt = '\n'.join([x['value'] for x in message if x['type'] == 'text'])
            image = None
        elif num_images == 1:
            prompt = '\n'.join([x['value'] for x in message if x['type'] == 'text'])
            image = [x['value'] for x in message if x['type'] == 'image'][0]
        else:
            prompt = '\n'.join([x['value'] if x['type'] == 'text' else '<image>' for x in message])
            if dataset == 'BLINK':
                image = concat_images_vlmeval(
                    [x['value'] for x in message if x['type'] == 'image'],
                    target_size=512)
            else:
                image = [x['value'] for x in message if x['type'] == 'image'][0]
        return prompt, image

    def dump_image(self, line, dataset):
        return self.dump_image_func(line)

    def set_dump_image(self, dump_image_func):
        self.dump_image_func = dump_image_func

    @staticmethod
    def _inspect_payload(payload) -> str:
        payload = cp.deepcopy(payload)

        def recursive_hide_base64(value):
            if isinstance(value, str) and (item := re.match(r'^data:[\w/]+;base64,', value)):
                head = item.group(0)
                return f'{head}<base64:{len(value) - len(head)}>'
            elif isinstance(value, dict):
                return {k: recursive_hide_base64(v) for k, v in value.items()}
            elif isinstance(value, list):
                return [recursive_hide_base64(v) for v in value]
            else:
                return value

        return json.dumps(recursive_hide_base64(payload), ensure_ascii=False, indent=2)
