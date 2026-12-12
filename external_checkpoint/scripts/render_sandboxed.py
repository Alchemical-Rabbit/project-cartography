"""Render one chat template with one JSON context in Jinja2's ImmutableSandboxedEnvironment.

Cross-check renderer only (the primary renderer is the runtime's own engine,
``test-chat-template --no-common``). Invoked by xc_template.py in a separate
``python3 -I`` process under prlimit (address space and CPU caps) and a timeout.
The template is data: it is parsed and interpreted by the sandbox, which blocks
attribute access to Python internals; no file, network or module access is
exposed to it. Usage: render_sandboxed.py TEMPLATE CONTEXT_JSON OUTPUT
"""
import json
import sys

from jinja2 import nodes
from jinja2.exceptions import TemplateError
from jinja2.ext import Extension, loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment


class Generation(Extension):
    """``{% generation %}...{% endgeneration %}`` as a pass-through (HF marks loss spans with it)."""
    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.Scope(body)


def raise_exception(msg):
    raise TemplateError(msg)


def meta(env, source: str) -> dict:
    """Parse only (nothing is rendered): context variables read, assignments and macros."""
    from jinja2 import meta as jmeta
    ast = env.parse(source)
    assigns = [{"name": n.target.name, "line": n.lineno, "block": isinstance(n, nodes.AssignBlock)}
               for n in ast.find_all((nodes.Assign, nodes.AssignBlock)) if isinstance(n.target, nodes.Name)]
    return {"undeclared_variables": sorted(jmeta.find_undeclared_variables(ast)),
            "assignments": assigns,
            "macros": [{"name": m.name, "line": m.lineno} for m in ast.find_all(nodes.Macro)],
            "n_if": sum(1 for _ in ast.find_all(nodes.If)), "n_for": sum(1 for _ in ast.find_all(nodes.For)),
            "n_output_nodes": sum(1 for _ in ast.find_all(nodes.Output))}


def main() -> None:
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                        extensions=[Generation, loopcontrols])
    if sys.argv[1] == "--meta":
        tmpl_path, out_path = sys.argv[2:4]
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(meta(env, open(tmpl_path, encoding="utf-8").read()), f, indent=1)
        return
    tmpl_path, ctx_path, out_path = sys.argv[1:4]
    env.filters["tojson"] = lambda x, indent=None, separators=None, sort_keys=False, ensure_ascii=False: \
        json.dumps(x, indent=indent, separators=separators, sort_keys=sort_keys, ensure_ascii=ensure_ascii)
    env.globals["raise_exception"] = raise_exception
    tmpl = env.from_string(open(tmpl_path, encoding="utf-8").read())
    ctx = json.load(open(ctx_path, encoding="utf-8"))
    out = tmpl.render(**ctx)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(out)


if __name__ == "__main__":
    main()
