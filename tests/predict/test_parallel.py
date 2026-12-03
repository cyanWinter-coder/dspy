import threading

import pytest

import dspy
from dspy.utils.callback import ACTIVE_CALL_ID, BaseCallback
from dspy.utils.dummies import DummyLM


def test_parallel_module():
    lm = DummyLM(
        [
            {"output": "test output 1"},
            {"output": "test output 2"},
            {"output": "test output 3"},
            {"output": "test output 4"},
            {"output": "test output 5"},
        ]
    )
    dspy.configure(lm=lm)

    class MyModule(dspy.Module):
        def __init__(self):
            super().__init__()
            self.predictor = dspy.Predict("input -> output")
            self.predictor2 = dspy.Predict("input -> output")

            self.parallel = dspy.Parallel(num_threads=2)

        def forward(self, input):
            return self.parallel(
                [
                    (self.predictor, input),
                    (self.predictor2, input),
                    (self.predictor, input),
                    (self.predictor2, input),
                    (self.predictor, input),
                ]
            )

    output = MyModule()(dspy.Example(input="test input").with_inputs("input"))

    expected_outputs = {f"test output {i}" for i in range(1, 6)}
    assert {r.output for r in output} == expected_outputs


def test_parallel_children_inherit_parent_callback_call_id():
    class Child(dspy.Module):
        def forward(self, value):
            return value

    class Parent(dspy.Module):
        def __init__(self, children):
            self.children = children
            self.parallel = dspy.Parallel(num_threads=2, disable_progress_bar=True)

        def forward(self):
            return self.parallel([(child, {"value": index}) for index, child in enumerate(self.children)])

    class LineageCallback(BaseCallback):
        def __init__(self):
            self.calls = []
            self.lock = threading.Lock()

        def on_module_start(self, call_id, instance, inputs):
            with self.lock:
                self.calls.append((instance, call_id, ACTIVE_CALL_ID.get()))

    children = [Child(), Child()]
    parent = Parent(children)
    callback = LineageCallback()
    dspy.configure(callbacks=[callback])

    assert parent() == [0, 1]

    parent_call = next(call for call in callback.calls if call[0] is parent)
    child_calls = [call for call in callback.calls if any(call[0] is child for child in children)]
    assert len(child_calls) == 2
    assert all(call[2] == parent_call[1] for call in child_calls)


def test_batch_module():
    lm = DummyLM(
        [
            {"output": "test output 1"},
            {"output": "test output 2"},
            {"output": "test output 3"},
            {"output": "test output 4"},
            {"output": "test output 5"},
        ]
    )
    res_lm = DummyLM(
        [
            {"output": "test output 1", "reasoning": "test reasoning 1"},
            {"output": "test output 2", "reasoning": "test reasoning 2"},
            {"output": "test output 3", "reasoning": "test reasoning 3"},
            {"output": "test output 4", "reasoning": "test reasoning 4"},
            {"output": "test output 5", "reasoning": "test reasoning 5"},
        ]
    )

    class MyModule(dspy.Module):
        def __init__(self):
            super().__init__()
            self.predictor = dspy.Predict("input -> output")
            self.predictor2 = dspy.Predict("input -> output, reasoning")

            self.parallel = dspy.Parallel(num_threads=2)

        def forward(self, input):
            with dspy.context(lm=lm):
                res1 = self.predictor.batch([input] * 5)

            with dspy.context(lm=res_lm):
                res2 = self.predictor2.batch([input] * 5)

            return (res1, res2)

    result, reason_result = MyModule()(dspy.Example(input="test input").with_inputs("input"))

    # Check that we got all expected outputs without caring about order
    expected_outputs = {f"test output {i}" for i in range(1, 6)}
    assert {r.output for r in result} == expected_outputs
    assert {r.output for r in reason_result} == expected_outputs

    # Check that reasoning matches outputs for reason_result
    for r in reason_result:
        num = r.output.split()[-1]  # get the number from "test output X"
        assert r.reasoning == f"test reasoning {num}"


def test_nested_parallel_module():
    lm = DummyLM(
        [
            {"output": "test output 1"},
            {"output": "test output 2"},
            {"output": "test output 3"},
            {"output": "test output 4"},
            {"output": "test output 5"},
        ]
    )
    dspy.configure(lm=lm)

    class MyModule(dspy.Module):
        def __init__(self):
            super().__init__()
            self.predictor = dspy.Predict("input -> output")
            self.predictor2 = dspy.Predict("input -> output")

            self.parallel = dspy.Parallel(num_threads=2)

        def forward(self, input):
            return self.parallel(
                [
                    (self.predictor, input),
                    (self.predictor2, input),
                    (
                        self.parallel,
                        [
                            (self.predictor2, input),
                            (self.predictor, input),
                        ],
                    ),
                ]
            )

    output = MyModule()(dspy.Example(input="test input").with_inputs("input"))

    # For nested structure, check first two outputs and nested outputs separately
    assert {output[0].output, output[1].output} <= {f"test output {i}" for i in range(1, 5)}
    assert {output[2][0].output, output[2][1].output} <= {f"test output {i}" for i in range(1, 5)}
    all_outputs = {output[0].output, output[1].output, output[2][0].output, output[2][1].output}
    assert len(all_outputs) == 4


def test_nested_batch_method():
    lm = DummyLM(
        [
            {"output": "test output 1"},
            {"output": "test output 2"},
            {"output": "test output 3"},
            {"output": "test output 4"},
            {"output": "test output 5"},
        ]
    )
    dspy.configure(lm=lm)

    class MyModule(dspy.Module):
        def __init__(self):
            super().__init__()
            self.predictor = dspy.Predict("input -> output")

        def forward(self, input):
            res = self.predictor.batch([dspy.Example(input=input).with_inputs("input")] * 2)

            return res

    result = MyModule().batch([dspy.Example(input="test input").with_inputs("input")] * 2)

    assert {result[0][0].output, result[0][1].output, result[1][0].output, result[1][1].output} == {
        "test output 1",
        "test output 2",
        "test output 3",
        "test output 4",
    }


def test_batch_with_failed_examples():
    class FailingModule(dspy.Module):
        def forward(self, value: int) -> str:
            if value == 42:
                raise ValueError("test error")
            return f"success-{value}"

    module = FailingModule()

    examples = [
        dspy.Example(value=1).with_inputs("value"),
        dspy.Example(value=42).with_inputs("value"),  # This will fail
        dspy.Example(value=3).with_inputs("value"),
    ]

    results, failed_examples, exceptions = module.batch(
        examples,
        return_failed_examples=True,
        provide_traceback=True,
    )

    assert results == ["success-1", None, "success-3"]

    assert len(failed_examples) == 1
    assert failed_examples[0].inputs()["value"] == 42

    assert len(exceptions) == 1
    assert isinstance(exceptions[0], ValueError)
    assert str(exceptions[0]) == "test error"


def test_parallel_timeout_and_straggler_limit_params():
    parallel_default = dspy.Parallel()
    assert parallel_default.timeout == 120
    assert parallel_default.straggler_limit == 3

    parallel_custom = dspy.Parallel(timeout=0, straggler_limit=5)
    assert parallel_custom.timeout == 0
    assert parallel_custom.straggler_limit == 5


def test_batch_timeout_and_straggler_limit_params():
    class SimpleModule(dspy.Module):
        def forward(self, value: int) -> int:
            return value * 2

    module = SimpleModule()
    examples = [
        dspy.Example(value=1).with_inputs("value"),
        dspy.Example(value=2).with_inputs("value"),
        dspy.Example(value=3).with_inputs("value"),
    ]

    results = module.batch(examples, timeout=0, straggler_limit=5)

    assert results == [2, 4, 6]


def test_parallel_isolate_failures_keeps_sibling_predictions():
    """A failing pair reports its own error without cancelling or losing other pairs."""
    lm = DummyLM([{"output": "one"}, {"output": "two"}, {"output": "three"}])
    dspy.configure(lm=lm)

    class Good(dspy.Module):
        def __init__(self):
            super().__init__()
            self.predictor = dspy.Predict("input -> output")

        def forward(self, input):
            return self.predictor(input=input)

    class Bad(dspy.Module):
        def forward(self, input):
            raise ValueError("module exploded")

    parallel = dspy.Parallel(
        num_threads=3, isolate_failures=True, return_failed_examples=True, disable_progress_bar=True
    )
    pairs = [(Good(), {"input": 0}), (Bad(), {"input": 1}), (Good(), {"input": 2})]
    results, failed_examples, exceptions = parallel.forward(pairs)

    assert results[0] is not None and results[2] is not None
    assert results[1] is None
    assert len(failed_examples) == 1
    assert failed_examples[0] == {"input": 1}
    assert len(exceptions) == 1 and isinstance(exceptions[0], ValueError)


def test_parallel_isolate_failures_callback_error_does_not_lose_results():
    """A callback that raises is isolated; every prediction still completes in order."""

    class ExplodingCallback(BaseCallback):
        def on_module_start(self, call_id, instance, inputs):
            raise RuntimeError("callback boom")

    # Dict-keyed answers are selected from the prompt content, so concurrent threads
    # do not race over a single shared answer iterator.
    lm = DummyLM({"<input>\n0\n</input>": {"output": "0"}, "<input>\n1\n</input>": {"output": "1"},
                  "<input>\n2\n</input>": {"output": "2"}})
    dspy.configure(lm=lm, callbacks=[ExplodingCallback()])

    predictor = dspy.Predict("input -> output")
    parallel = dspy.Parallel(num_threads=3, isolate_failures=True, disable_progress_bar=True)
    results = parallel([(predictor, {"input": i}) for i in range(3)])

    assert len(results) == 3
    assert all(result is not None for result in results)
    assert [result.output for result in results] == ["0", "1", "2"]


def test_parallel_default_mode_still_halts_on_error_budget():
    """Without isolate_failures, max_errors=1 retains the aggregate cancellation behavior."""

    class Bad(dspy.Module):
        def forward(self, input):
            raise ValueError("boom")

    parallel = dspy.Parallel(num_threads=2, max_errors=1, disable_progress_bar=True)
    with pytest.raises(Exception, match=r"Execution cancelled due to errors or interruption."):
        parallel([(Bad(), {"input": i}) for i in range(3)])


def test_parallel_isolate_failures_reports_invalid_pair_without_losing_siblings():
    """An invalid pair (fails the normal input-type validation) is isolated to its own slot."""

    class Good(dspy.Module):
        def forward(self, value: int) -> int:
            return value + 1

    parallel = dspy.Parallel(
        num_threads=2, isolate_failures=True, return_failed_examples=True, disable_progress_bar=True
    )
    # An int is not a supported example type; the other pair still succeeds.
    results, failed_examples, exceptions = parallel.forward([(Good(), {"value": 1}), (Good(), 123)])

    assert results[0] == 2
    assert results[1] is None
    assert len(failed_examples) == 1
    assert isinstance(exceptions[0], ValueError)
    assert "Invalid example type" in str(exceptions[0])


def test_parallel_single_call_path_unchanged():
    """A single (module, example) pair returns its bare result, not a list, with no callbacks set."""
    dspy.configure(lm=DummyLM([{"output": "only"}]), callbacks=[])

    class One(dspy.Module):
        def __init__(self):
            super().__init__()
            self.predictor = dspy.Predict("input -> output")

        def forward(self, input):
            return self.predictor(input=input)

    parallel = dspy.Parallel(num_threads=1, disable_progress_bar=True)
    result = parallel([(One(), {"input": "x"})])
    assert len(result) == 1 and result[0].output == "only"
