"""Create source, indicator, and geotherm connectors.

A lithosphere indicator and its geotherm read the same reconstructed points,
and they must read them at the same age. Building the two connectors by hand
means constructing the Source once and remembering to pass it to both; forget,
and the model quietly advances the gtrack producer twice per timestep and pays
for two point clouds. A factory holds one source and hands it to every
connector it creates, so the sharing is the default rather than a thing to
remember.

``ConnectorFactory`` is the general form: give it the classes to use, or assign
the objects directly. ``LithosphereConnectorFactory`` and
``PolygonConnectorFactory`` are presets that fix those classes for the global
and bounded cases. The ``create_*`` methods forward their arguments to those
classes, which hold the defaults.

Every slot is write-once, and the connectors are cached properties. Reassigning
a source after a connector exists would leave the two disagreeing about which
points they read, so the factory refuses instead.
"""

import inspect
from functools import cached_property

from .connectors import ScalarFieldConnector
from .outputs import (
    HalfSpaceCoolingGeotherm,
    BoundedLinearGeotherm,
    OutputStrategy,
    BoundedLayerIndicator,
    GlobalLayerIndicator,
)
from .sources import PointCloudSource, Source

__all__ = [
    "ConnectorFactory",
    "LithosphereConnectorFactory",
    "PolygonConnectorFactory",
]

# The settings a factory may forward: the keyword-only parameters of the
# connector, which excludes the source and the output that the factory supplies.
_CONNECTOR_KEYWORDS = frozenset(
    name
    for name, parameter in inspect.signature(ScalarFieldConnector.__init__).parameters.items()
    if parameter.kind is inspect.Parameter.KEYWORD_ONLY
)


class ConnectorFactory:
    """Create linked source, indicator, and geotherm connectors.

    The indicator and the geotherm share one source. Each slot takes exactly
    one object, which a caller either assigns directly or builds through the
    matching ``create_*`` method, and a second attempt at the same slot raises.

    Args:
        source_class: Source class that ``create_source`` instantiates.
        output_class: Output class that ``create_indicator_output`` instantiates.
        geotherm_output_class: Output class that ``create_geotherm_output``
            instantiates.
        **connector_kwargs: Keyword arguments for every
            ``ScalarFieldConnector`` this factory creates: ``mesh``,
            ``interpolation`` and ``gc_collect_frequency``.

    Raises:
        TypeError: If a keyword in ``connector_kwargs`` is not a keyword of
            ``ScalarFieldConnector``.

    Examples:
        >>> factory = ConnectorFactory()
        >>> factory.source = source
        >>> factory.output = output
        >>> indicator = factory.indicator

        >>> factory = ConnectorFactory(
        ...     source_class=PointCloudSource,
        ...     output_class=GlobalLayerIndicator,
        ... )
        >>> factory.create_source(lithosphere_cloud_source, plate_model)
        >>> factory.create_indicator_output()
        >>> indicator = factory.indicator
    """

    def __init__(
        self,
        source_class: type[Source] | None = None,
        output_class: type[OutputStrategy] | None = None,
        geotherm_output_class: type[OutputStrategy] | None = None,
        **connector_kwargs,
    ):
        if unknown := connector_kwargs.keys() - _CONNECTOR_KEYWORDS:
            raise TypeError(
                f"Unknown ScalarFieldConnector keywords {sorted(unknown)}; "
                f"expected some of {sorted(_CONNECTOR_KEYWORDS)}."
            )
        self._source_class = source_class
        self._output_class = output_class
        self._geotherm_output_class = geotherm_output_class
        self._source: Source | None = None
        self._output: OutputStrategy | None = None
        self._geotherm_output: OutputStrategy | None = None
        self._connector_kwargs = connector_kwargs

    @property
    def source(self):
        """Return the source that every connector from this factory shares."""
        return self._source

    @source.setter
    def source(self, source: Source | None):
        if self._source is not None:
            raise RuntimeError("This factory already has a source.")
        self._source = source

    def create_source(self, *source_args, **source_kwargs):
        """Create the shared source with the configured source class.

        Args:
            *source_args: Positional arguments for the source class.
            **source_kwargs: Keyword arguments for the source class.

        Raises:
            RuntimeError: If this factory already has a source.
            TypeError: If no source class was configured.
        """
        if self._source_class is None:
            raise TypeError("The source class is not configured.")
        self.source = self._source_class(*source_args, **source_kwargs)

    @property
    def output(self):
        """Return the output strategy that creates the indicator field."""
        return self._output

    @output.setter
    def output(self, output: OutputStrategy | None):
        if self._output is not None:
            raise RuntimeError("This factory already has an indicator output.")
        self._output = output

    def create_indicator_output(self, **output_kwargs):
        """Create the indicator output with the configured output class.

        Args:
            **output_kwargs: Keyword arguments for the output class.

        Raises:
            RuntimeError: If this factory already has an indicator output.
            TypeError: If no indicator output class was configured.
        """
        if self._output_class is None:
            raise TypeError("The indicator output class is not configured.")
        self.output = self._output_class(**output_kwargs)

    @property
    def geotherm_output(self):
        """Return the output strategy that creates the geotherm field."""
        return self._geotherm_output

    @geotherm_output.setter
    def geotherm_output(self, geotherm_output: OutputStrategy | None):
        if self._geotherm_output is not None:
            raise RuntimeError("This factory already has a geotherm output.")
        self._geotherm_output = geotherm_output

    def create_geotherm_output(self, **output_kwargs):
        """Create the geotherm output with the configured output class.

        Args:
            **output_kwargs: Keyword arguments for the output class.

        Raises:
            RuntimeError: If this factory already has a geotherm output.
            TypeError: If no geotherm output class was configured.
        """
        if self._geotherm_output_class is None:
            raise TypeError("The geotherm output class is not configured.")
        self.geotherm_output = self._geotherm_output_class(**output_kwargs)

    def _build_connector(self, output: OutputStrategy | None, name: str):
        """Pair the shared source with one output in a new connector.

        Args:
            output: The output in the slot that ``name`` describes.
            name: ``"indicator"`` or ``"geotherm"``, for the error message.

        Raises:
            RuntimeError: If the source or the output is missing.
        """
        if self._source is None:
            raise RuntimeError(
                f"A source must be created or assigned before you access the {name}"
            )
        if output is None:
            raise RuntimeError(
                f"The {name} output must be created or assigned before you access "
                f"the {name}"
            )
        return ScalarFieldConnector(self._source, output, **self._connector_kwargs)

    @cached_property
    def indicator(self):
        """Return the indicator connector, building it on first access.

        The connector revalidates the source against the output, because a
        caller can build a ``ScalarFieldConnector`` directly and bypass this
        factory altogether.

        Returns:
            The ``ScalarFieldConnector`` pairing the shared source with the
            indicator output.

        Raises:
            RuntimeError: If the source or the indicator output is missing.
        """
        return self._build_connector(self._output, "indicator")

    @cached_property
    def geotherm(self):
        """Return the geotherm connector, building it on first access.

        Returns:
            The ``ScalarFieldConnector`` pairing the shared source with the
            geotherm output.

        Raises:
            RuntimeError: If the source or the geotherm output is missing.
        """
        return self._build_connector(self._geotherm_output, "geotherm")


class LithosphereConnectorFactory(ConnectorFactory):
    """Create connectors for a global lithosphere source.

    Fixes the classes to ``PointCloudSource``, ``GlobalLayerIndicator`` and
    ``HalfSpaceCoolingGeotherm``, which is the combination for a layer that
    covers the sphere, such as the gtrack lithosphere cloud with its oceanic
    and continental points. ``create_indicator_output`` and
    ``create_geotherm_output`` take the keyword arguments of the two output
    classes.

    Args:
        **connector_kwargs: Keyword arguments for every
            ``ScalarFieldConnector`` this factory creates.
    """

    def __init__(self, **connector_kwargs):
        super().__init__(
            PointCloudSource,
            GlobalLayerIndicator,
            HalfSpaceCoolingGeotherm,
            **connector_kwargs,
        )


class PolygonConnectorFactory(ConnectorFactory):
    """Create connectors for a bounded polygon source.

    Fixes the classes to ``PointCloudSource``, ``BoundedLayerIndicator`` and
    ``BoundedLinearGeotherm``, which is the combination for a layer confined to
    polygons, such as continental lithosphere. ``create_indicator_output`` and
    ``create_geotherm_output`` take the keyword arguments of the two output
    classes.

    Args:
        **connector_kwargs: Keyword arguments for every
            ``ScalarFieldConnector`` this factory creates.
    """

    def __init__(self, **connector_kwargs):
        super().__init__(
            PointCloudSource,
            BoundedLayerIndicator,
            BoundedLinearGeotherm,
            **connector_kwargs,
        )
