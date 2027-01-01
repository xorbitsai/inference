# Copyright 2022-2026 Xinference Holdings Pte. Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


class RequestQueueFullError(RuntimeError):
    """The request could not obtain a serving slot before its deadline."""


class PrefillRedirect(Exception):
    """Internal handoff of unsubmitted work to an already reserved replica."""

    def __init__(self, model, reservation_id: str):
        super().__init__(model, reservation_id)
        self.model = model
        self.reservation_id = reservation_id

    def __str__(self) -> str:
        return "Prefill redirected before submission"


class BatchRequestRedirect(Exception):
    """A queued request was claimed for another replica before inference."""


class ModelNotReadyError(Exception):
    """Raised when a model is still loading and cannot serve requests yet."""

    pass


class AssistantModelUnavailableError(ModelNotReadyError):
    """The admitted replica cannot serve the assistant binding."""

    def __init__(self, detail: str | dict):
        super().__init__(detail)
        self.detail = detail


class InvalidModelRequestError(ValueError):
    """Raised by explicit model validators for invalid request parameters."""

    @property
    def client_message(self) -> str:
        """Return the validation message without xoscar's actor prefix."""
        if self.args:
            return str(self.args[0])
        return "Invalid model request."


class RequestIdConflictError(Exception):
    """A request ID is already active or blocked by a previous abort."""

    @property
    def client_message(self) -> str:
        """Return the admission message without xoscar's actor prefix."""
        if self.args:
            return str(self.args[0])
        return "Request ID conflicts with an active request or abort block."


class InvalidAudioInputError(ValueError):
    """Raised when client-provided audio cannot be used by a model."""

    @property
    def client_message(self) -> str:
        """Return a stable message without xoscar's actor diagnostic prefix."""
        if self.args:
            return str(self.args[0])
        return "Invalid audio input."


class ModelCatalogUpdateError(RuntimeError):
    """A worker could not download or store a model catalog update."""


class ModelCatalogUnavailableError(ModelCatalogUpdateError):
    """No workers are available to refresh the model catalog."""


class ModelReloadInProgress(RuntimeError):
    """A model-wide reload has admitted its replica snapshot."""


class ScaleInNotStarted(RuntimeError):
    """The Worker rejected this scale-in before claiming the replica for teardown."""


class DrainReplicaChanged(ValueError):
    """The Worker no longer owns the ready replica instances in a drain."""

    def __init__(
        self,
        message: str = "A replica changed during manual drain; the drain was cancelled",
    ):
        super().__init__(message)
