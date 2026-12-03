"""Validación visual de la demostración local mediante Chromium."""
from pathlib import Path

from playwright.sync_api import sync_playwright, expect


def main():
    output = Path("browser-evidence")
    output.mkdir(exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto("http://localhost:5173")
        expect(page.get_by_role("heading", name="Monitoreo de Deslizamientos")).to_be_visible()
        expect(page.locator("body")).to_have_css("background-color", "rgb(15, 23, 42)")
        values = {"precipitacion_24h_mm":"10", "precipitacion_3d_mm":"35",
                  "precipitacion_7d_mm":"100", "pendiente_grados":"30",
                  "elevacion_m":"2500", "humedad_pct":"60"}
        for key, value in values.items():
            page.locator(f'input[name="{key}"]').fill(value)
        with page.expect_response(lambda res: res.url.endswith("/predecir") and res.request.method=="POST") as prediction:
            page.locator('button[type="submit"]').click()
        assert prediction.value.status == 200
        expect(page.get_by_role("heading", name="Predicción Actual")).to_be_visible()
        page.screenshot(path=str(output/"01-dashboard.png"),full_page=True)
        page.get_by_text("Resultados", exact=True).first.click()
        expect(page.get_by_role("heading", name="Qué tan bien distingue eventos el modelo")).to_be_visible(timeout=30000)
        expect(page.locator("#confusion-title")).to_be_visible()
        expect(page.locator(".results-chart path.recharts-rectangle").first).to_be_visible()
        page.screenshot(path=str(output/"02-resultados.png"),full_page=True)
        page.get_by_text("IA / K-Means", exact=True).first.click()
        page.wait_for_load_state("networkidle")
        page.screenshot(path=str(output/"03-segmentacion.png"),full_page=True)
        page.get_by_text("Configuración", exact=True).first.click()
        expect(page.get_by_role("heading", name="Configuración")).to_be_visible()
        page.screenshot(path=str(output/"04-configuracion.png"),full_page=True)
        page.set_viewport_size({"width": 390, "height": 844})
        for menu, heading, screenshot in (
            ("Dashboard", "Monitoreo de Deslizamientos", "05-dashboard-movil.png"),
            ("Resultados", "Qué tan bien distingue eventos el modelo", "06-resultados-movil.png"),
        ):
            page.get_by_text(menu, exact=True).first.click()
            expect(page.get_by_role("heading", name=heading)).to_be_visible()
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), menu
            page.screenshot(path=str(output/screenshot), full_page=True)
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    main()
